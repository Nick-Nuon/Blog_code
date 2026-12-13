#!/usr/bin/env python3
"""Small shared correctness and CUDA-graph benchmark for the three R12 kernels."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
from triton.testing import do_bench_cudagraph

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "kernels" / "triton"))
from baseline import _register_window_5x5


def load_launcher(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


inline = load_launcher("r12_inline", ROOT / "kernels/mojo_inline/vdn_spatial_mojo.py")
masked = load_launcher("r12_masked", ROOT / "kernels/mojo_masked/vdn_spatial_mojo.py")


def launch(name, tokens, weight, output, frames):
    if name == "triton":
        return _register_window_5x5[(frames * 14, 224)](
            tokens, weight, output, 24, 42, 7168, tokens.stride(0), 12, 2, 3, 32,
            num_warps=2, num_stages=1, maxnreg=128)
    if name == "mojo_inline_ptx":
        return inline.launch_out(tokens, weight, output)
    if name == "mojo_masked_load":
        return masked.launch_out(tokens, weight, output)
    raise ValueError(name)


def capture_and_check(call, output, reference, device):
    """Capture and replay on a non-default PyTorch stream, then compare bits."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            call()
        output.fill_(float("nan"))
        graph.replay()
    stream.synchronize()
    return torch.equal(output, reference), int(stream.cuda_stream)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, nargs="+", default=[35, 70])
    parser.add_argument("--seed", type=int, default=106)
    parser.add_argument("--rep-ms", type=int, default=100,
                        help="Triton do_bench_cudagraph repetition target")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("The preserved Mojo cubins require an NVIDIA SM100 GPU (B200).")
    if "B200" not in torch.cuda.get_device_name():
        raise RuntimeError("The preserved Mojo cubins were validated on B200; use that GPU.")
    device = torch.device("cuda")
    inline.preload(device)
    masked.preload(device)
    torch.manual_seed(args.seed)

    result = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "method": "triton.testing.do_bench_cudagraph; return_mode=median",
        "rep_ms": args.rep_ms,
        "seed": args.seed,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton.__version__,
            "cuda_python": package_version("cuda-python"),
            "cuda_bindings": package_version("cuda-bindings"),
            "runtime_image": os.environ.get("R12_RUNTIME_IMAGE", "local"),
            "build_provenance": {
                "mojo_aot_toolchain": "Mojo 1.2.0 (2016d0cd); CUDA 12.9 ptxas-blackwell",
                "max": "26.7.0 (pixi.lock)",
                "pixi_lock_sha256": hashlib.sha256(
                    (ROOT / "pixi.lock").read_bytes()).hexdigest(),
                "execution_uses_mojo_or_max_runtime": False,
            },
            "driver": subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, capture_output=True, check=True).stdout.strip(),
        },
        "gpu": {"name": torch.cuda.get_device_name(),
                "capability": list(torch.cuda.get_device_capability())},
        "cubin_sha256": {
            "mojo_inline_ptx": inline.loaded_cubin_sha256(device),
            "mojo_masked_load": masked.loaded_cubin_sha256(device),
        },
        "cases": [],
    }

    names = ("triton", "mojo_inline_ptx", "mojo_masked_load")
    for frames in args.frames:
        positions = frames * 24 * 42
        qkv = torch.randn((positions, 3, 56, 128), device=device,
                          dtype=torch.bfloat16)
        weight = torch.randn((7168, 1, 5, 5), device=device,
                             dtype=torch.bfloat16) * 0.04

        for projection, slot in (("K", 1), ("V", 2)):
            tokens = qkv[:, slot]
            outputs = {name: torch.empty((frames, 24 * 42, 7168), device=device,
                                         dtype=torch.bfloat16) for name in names}
            calls = {name: (lambda n=name: launch(n, tokens, weight, outputs[n], frames))
                     for name in names}

            if "triton" not in result["cubin_sha256"]:
                compiled = _register_window_5x5.warmup(
                    tokens, weight, outputs["triton"], 24, 42, 7168, tokens.stride(0),
                    12, 2, 3, 32, grid=(frames * 14, 224),
                    num_warps=2, num_stages=1, maxnreg=128)
                result["cubin_sha256"]["triton"] = hashlib.sha256(
                    compiled.asm["cubin"]).hexdigest()

            # Triton is the existing reference. Every comparison is exact BF16 equality.
            for name in names:
                calls[name]()
            torch.cuda.synchronize(device)
            reference = outputs["triton"].clone()
            eager_correct = {name: torch.equal(outputs[name], reference) for name in names}
            if not all(eager_correct.values()):
                raise AssertionError(f"Eager bitwise mismatch: {frames} frames, {projection}: {eager_correct}")

            graph_correct = {}
            graph_streams = {}
            for name in names:
                graph_correct[name], graph_streams[name] = capture_and_check(
                    calls[name], outputs[name], reference, device)
            if not all(graph_correct.values()):
                raise AssertionError(f"CUDA graph mismatch: {frames} frames, {projection}: {graph_correct}")

            # The same preallocated output and inputs are used for every variant.
            latency_ms = {
                name: do_bench_cudagraph(calls[name], rep=args.rep_ms,
                                         return_mode="median")
                for name in names
            }
            result["cases"].append({
                "frames": frames,
                "projection": projection,
                "input_stride": list(tokens.stride()),
                "storage_offset": tokens.storage_offset(),
                "eager_bitwise_correct": eager_correct,
                "cuda_graph_bitwise_correct": graph_correct,
                "non_default_stream_ptrs": graph_streams,
                "cuda_graph_median_ms": latency_ms,
            })

    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    output_dir = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"result": str(result_path), "cuda_graph_median_ms": [
        {"frames": row["frames"], "projection": row["projection"],
         **row["cuda_graph_median_ms"]} for row in result["cases"]]}, indent=2))


if __name__ == "__main__":
    main()
