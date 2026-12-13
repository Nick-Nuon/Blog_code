# SPDX-License-Identifier: Apache-2.0
"""Optional SM100 R12 launcher for the ahead of time compiled Mojo cubin."""

from ctypes import c_void_p
from functools import lru_cache
from pathlib import Path

import torch
from cuda.bindings import driver
import hashlib

_HEIGHT, _WIDTH, _CHANNELS = 24, 42, 7168
_SYMBOL = b"mojo_r12_spatial_r12_kernel6A6A6A6AcB6A6A_9ac0233d7b189cfe"
_CUBIN = Path(__file__).with_name("kernel.cubin")
_DEVICE_POINTERS = (c_void_p, c_void_p, c_void_p)
_LOADED_CUBIN_SHA256 = {}


def _check(result, operation):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{operation} failed: {status.name}")
    return values


@lru_cache(maxsize=None)
def _kernel(device_index):
    # Retain both handles for the process lifetime. Captured graphs still
    # reference the function after this Python call returns.
    with torch.cuda.device(device_index):
        _check(driver.cuInit(0), "cuInit")
        torch.cuda.current_stream(device_index)  # Initialize the PyTorch context.
        cubin = _CUBIN.read_bytes()
        module, = _check(driver.cuModuleLoadData(cubin), "cuModuleLoadData")
        _LOADED_CUBIN_SHA256[device_index] = hashlib.sha256(cubin).hexdigest()
        function, = _check(driver.cuModuleGetFunction(module, _SYMBOL), "cuModuleGetFunction")
        # Force lazy CUDA module loading outside graph capture.
        _check(driver.cuFuncGetAttribute(driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS,
                                         function), "cuFuncGetAttribute")
        return module, function


def preload(device):
    """Load the cubin in PyTorch's context before graph capture."""
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device) != (10, 0):
        raise ValueError("Mojo R12 requires an NVIDIA SM100 CUDA device")
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Load the Mojo R12 cubin before CUDA Graph capture")
        _kernel(index)


def loaded_cubin_sha256(device):
    """Hash the exact bytes passed to cuModuleLoadData for this device."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        _kernel(index)
        return _LOADED_CUBIN_SHA256[index]


def supports(tokens, weight, frames, grid_h, grid_w):
    """Match the validated layout, including the interleaved K/V view stride."""
    return (
        tokens.is_cuda
        and torch.version.hip is None
        and not torch.is_grad_enabled()
        and frames in (35, 70)
        and (grid_h, grid_w) == (_HEIGHT, _WIDTH)
        and tokens.shape == (frames * _HEIGHT * _WIDTH, 56, 128)
        and tokens.stride() == (3 * _CHANNELS, 128, 1)
        and tokens.dtype == torch.bfloat16
        and weight.device == tokens.device
        and weight.dtype == tokens.dtype
        and weight.shape == (_CHANNELS, 1, 5, 5)
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(tokens.device) == (10, 0)
    )


@torch.library.custom_op("vdn_mojo_r12_intrinsic::launch_out", mutates_args={"output"}, device_types="cuda")
def launch_out(tokens: torch.Tensor, weight: torch.Tensor, output: torch.Tensor) -> None:
    """Enqueue R12 on the current stream with the destination as the third GPU argument."""
    frames = output.shape[0]
    if not supports(tokens, weight, frames, _HEIGHT, _WIDTH):
        raise ValueError("Unsupported Mojo R12 input")
    if (output.shape != (frames, _HEIGHT * _WIDTH, _CHANNELS)
            or output.dtype != tokens.dtype or output.device != tokens.device
            or not output.is_contiguous()):
        raise ValueError("Expected a dense BF16 R12 output on the input device")
    if output.untyped_storage().data_ptr() in (
        tokens.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr()
    ):
        raise ValueError("R12 output must have separate storage")

    with torch.cuda.device(tokens.device):
        _, function = _kernel(tokens.device.index)
        stream = torch.cuda.current_stream(tokens.device)
        # The three kernel arguments are raw device pointers. data_ptr() on a
        # K or V view includes its storage offset without allocating a tensor.
        args = (tokens.data_ptr(), weight.data_ptr(), output.data_ptr())
        status, = driver.cuLaunchKernel(
            function, frames * 14, 224, 1, 64, 1, 1, 0,
            driver.CUstream(stream.cuda_stream), (args, _DEVICE_POINTERS), 0,
        )
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Mojo R12 CUDA launch failed: {status.name}")


@launch_out.register_fake
def _fake_launch_out(tokens, weight, output):
    return None


def vdn_spatial_conv(tokens, weight, frames, grid_h, grid_w):
    """Match the SGLang spatial op signature and allocate its final output."""
    if not supports(tokens, weight, frames, grid_h, grid_w):
        raise ValueError("Unsupported Mojo R12 workload")
    output = torch.empty((frames, grid_h * grid_w, _CHANNELS),
                         dtype=tokens.dtype, device=tokens.device)
    launch_out(tokens, weight, output)
    return output
