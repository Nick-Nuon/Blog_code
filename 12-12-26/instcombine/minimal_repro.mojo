from max.gpu import thread_idx
from max.gpu.host import DeviceContext
from std.math import fma
from std.memory.unsafe import bitcast
from std.sys import inlined_assembly
from std.sys.intrinsics import masked_load

comptime BF16 = Scalar[DType.bfloat16]
comptime BPtr = Pointer[BF16, ImmUntrackedOrigin]
comptime FPtr = Pointer[Scalar[DType.float32], MutUntrackedOrigin]

def uncond(a: BPtr, b: BPtr, o: FPtr):
    var i = Int(thread_idx.x)
    var av = a[i]
    var bv = b[i]
    o[i] = fma(av.cast[DType.float32](), bv.cast[DType.float32](), 1.25)

def cond(a: BPtr, b: BPtr, o: FPtr):
    var i = Int(thread_idx.x)
    var valid = (i & 1) == 0
    var av: BF16 = 0
    if valid:
        av = a[i]
    var bv = b[i]
    o[i] = fma(av.cast[DType.float32](), bv.cast[DType.float32](), 1.25)

def masked(a: BPtr, b: BPtr, o: FPtr):
    var i = Int(thread_idx.x)
    var valid = (i & 1) == 0
    var p = Pointer[BF16, ImmUntrackedOrigin](unsafe_from_address=Int(a) + i * 2)
    var av = masked_load[1](p, SIMD[DType.bool, 1](valid), SIMD[DType.bfloat16, 1](0))[0]
    var bv = b[i]
    o[i] = fma(av.cast[DType.float32](), bv.cast[DType.float32](), 1.25)

def asmload(a: BPtr, b: BPtr, o: FPtr):
    var i = Int(thread_idx.x)
    var valid = (i & 1) == 0
    var addr = Int64(Int(a) + i * 2)
    var raw = inlined_assembly["{ .reg .pred p; setp.ne.u32 p, $2, 0; mov.u16 $0, 0; @p ld.global.b16 $0, [$1]; }", UInt16, constraints="=h,l,r"](addr, UInt32(valid))
    var av = bitcast[DType.bfloat16](raw)
    var bv = b[i]
    o[i] = fma(av.cast[DType.float32](), bv.cast[DType.float32](), 1.25)

def main() raises:
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[DType.bfloat16](64)
    var b = ctx.enqueue_create_buffer[DType.bfloat16](64)
    var o = ctx.enqueue_create_buffer[DType.float32](64)
    ctx.enqueue_function[uncond](a.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), b.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), o.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), grid_dim=1, block_dim=64)
    ctx.enqueue_function[cond](a.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), b.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), o.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), grid_dim=1, block_dim=64)
    ctx.enqueue_function[masked](a.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), b.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), o.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), grid_dim=1, block_dim=64)
    ctx.enqueue_function[asmload](a.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), b.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), o.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), grid_dim=1, block_dim=64)
    ctx.synchronize()
