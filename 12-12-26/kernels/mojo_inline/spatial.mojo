# SPDX-License-Identifier: Apache-2.0
# Schedule translated from the user's vdn-r12-early-store/baseline.py.
import extensibility

from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import ceildiv, fma
from std.memory.unsafe import bitcast
from std.sys import inlined_assembly
from std.utils import StaticTuple

comptime rows = 12
comptime columns = 3
comptime groups = 2
comptime block_channels = WARP_SIZE
comptime channels = 56 * 128
comptime input_stride = 3 * channels
comptime BF16 = Scalar[DType.bfloat16]
comptime InputPtr = Pointer[BF16, ImmUntrackedOrigin]
comptime OutputPtr = Pointer[BF16, MutUntrackedOrigin]


@inline(.always)
def load_pixel[width: Int](row: Int, col: Int32, valid_row: Bool) -> BF16:
    var valid = valid_row & (UInt32(col) < UInt32(width))
    var bits = inlined_assembly[
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; mov.u16 $0, 0; @p ld.global.b16 $0, [$1]; }",
        UInt16,
        constraints="=h,l,r",
        has_side_effect=False,
    ](Int64(row + Int(col * Int32(input_stride * 2))), UInt32(valid))
    return bitcast[DType.bfloat16](bits)


@inline(.always)
def store_pixel(y: OutputPtr, index: Int, value: BF16, valid: Bool):
    inlined_assembly[
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.global.b16 [$0], $1; }",
        NoneType,
        constraints="l,h,r,~{memory}",
    ](Int64(Int(y.unsafe_offset(index))), bitcast[DType.uint16](value), UInt32(valid))


# Match the R12 thread block geometry and Triton's per-thread register cap.
@__llvm_metadata(`nvvm.reqntid`=StaticTuple[Int32, 1](64), `nvvm.maxnreg`=__mlir_attr.`128 : i32`)
def r12_kernel[height: Int, width: Int](x: InputPtr, w: InputPtr, y: OutputPtr):
    comptime nx = Int32(ceildiv(width, groups * columns))
    comptime ny = Int32(ceildiv(height, rows))
    var tile = UInt32(block_idx.x)
    var lane = UInt32(thread_idx.x)
    var frame = Int32(tile // UInt32(nx * ny))
    var y0 = Int32(tile // UInt32(nx) % UInt32(ny)) * Int32(rows)
    var x0 = Int32(tile % UInt32(nx) * UInt32(groups) + lane // UInt32(block_channels)) * Int32(columns)
    var channel = Int32(UInt32(block_idx.y) * UInt32(block_channels) + lane % UInt32(block_channels))

    # Constant indices let the compiler keep the 36 scalar sums in registers.
    var sums = SIMD[DType.float32, 64](0)
    comptime for source_row in range(rows + 4):
        var sy = y0 + Int32(source_row - 2)
        var valid_row = UInt32(sy) < UInt32(height)
        # Widen before applying the byte stride. The 70-frame allocation
        # exceeds 2 GiB, while the coordinate arithmetic fits in 32 bits.
        var row_ptr = Int(x) + Int((frame * Int32(height) + sy) * Int32(width)) * (input_stride * 2) + Int(channel * 2)
        var left = load_pixel[width](row_ptr, x0 - 2, valid_row)
        var middle = load_pixel[width](row_ptr, x0 - 1, valid_row)
        comptime for kx in range(5):
            var right = load_pixel[width](row_ptr, x0 + Int32(kx), valid_row)
            comptime for row in range(rows):
                comptime if row <= source_row < row + 5:
                    comptime ky = source_row - row
                    var weight = w[unsafe_offset=Int(channel * 25 + Int32(ky * 5 + kx))].cast[DType.float32]()
                    sums[row * columns] = fma(left.cast[DType.float32](), weight, sums[row * columns])
                    sums[row * columns + 1] = fma(middle.cast[DType.float32](), weight, sums[row * columns + 1])
                    sums[row * columns + 2] = fma(right.cast[DType.float32](), weight, sums[row * columns + 2])
            left = middle
            middle = right

    comptime for row in range(rows):
        comptime for col in range(columns):
            var oy = y0 + Int32(row)
            var ox = x0 + Int32(col)
            var p = (frame * Int32(height) + oy) * Int32(width) + ox
            store_pixel(y, Int(p) * channels + Int(channel),
                        sums[row * columns + col].cast[DType.bfloat16](),
                        (oy < Int32(height)) & (ox < Int32(width)))


def enqueue_r12[height: Int, width: Int](
    ctx: DeviceContext, x: InputPtr, w: InputPtr, y: OutputPtr, frames: Int
) raises:
    comptime kernel = r12_kernel[height, width]
    ctx.enqueue_function[kernel](
        x, w, y,
        grid_dim=(frames * ceildiv(height, rows) * ceildiv(width, groups * columns),
                  channels // block_channels),
        block_dim=groups * block_channels,
    )


@extensibility.register("vdn_r12_spatial")
struct VDNR12Spatial:
    @staticmethod
    def execute[height: Int, width: Int, slot: Int](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert height > 0 and width > 0
        comptime assert slot == 1 or slot == 2
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert type_of(output).rank == 3 and type_of(qkv).rank == 4
        comptime assert type_of(weight).rank == 4
        comptime assert type_of(output).dtype == .bfloat16
        comptime assert type_of(output).mut
        comptime assert type_of(qkv).dtype == .bfloat16
        comptime assert type_of(weight).dtype == .bfloat16
        var dst = output.to_tile_tensor()
        var src = qkv.to_tile_tensor().as_imm()
        var filt = weight.to_tile_tensor().as_imm()
        var frames = Int(dst.dim[0]())
        if (Int(dst.dim[1]()) != height * width or Int(dst.dim[2]()) != channels
            or Int(src.dim[0]()) != frames * height * width or Int(src.dim[1]()) != 3
            or Int(src.dim[2]()) != 56 or Int(src.dim[3]()) != 128
            or Int(filt.dim[0]()) != channels or Int(filt.dim[1]()) != 1
            or Int(filt.dim[2]()) != 5 or Int(filt.dim[3]()) != 5):
            raise Error("R12 requires packed QKV [F*H*W,3,56,128], filter [7168,1,5,5], and output [F,H*W,7168]")
        # Tensor dtype is checked above, but the generic TileTensor pointer
        # retains its dependent type at this boundary.
        var x = src.unsafe_ptr().unsafe_bitcast[BF16]().unsafe_offset(slot * channels)
        var w = filt.unsafe_ptr().unsafe_bitcast[BF16]()
        var y = dst.unsafe_ptr().unsafe_bitcast[BF16]().unsafe_mut_cast[True]()
        enqueue_r12[height, width](ctx, x, w, y, frames)
