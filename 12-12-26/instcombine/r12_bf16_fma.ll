; Minimal NVPTX mixed BF16 x BF16 + FP32 FMA reproducer.
; Standalone: no Mojo runtime or host code is required.
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @direct(ptr %a, ptr %b, ptr %out) #0 {
entry:
  %av = load bfloat, ptr %a, align 2
  %bv = load bfloat, ptr %b, align 2
  %af = fpext bfloat %av to float
  %bf = fpext bfloat %bv to float
  %r = call float @llvm.fma.f32(float %af, float %bf, float 1.250000e+00)
  store float %r, ptr %out, align 4
  ret void
}

define ptx_kernel void @phi_masked(ptr %a, ptr %b, ptr %out, i1 %take_a) #0 {
entry:
  br i1 %take_a, label %load_a, label %zero

load_a:
  %av = load bfloat, ptr %a, align 2
  br label %join

zero:
  br label %join

join:
  %av.merge = phi bfloat [ %av, %load_a ], [ 0.000000e+00, %zero ]
  %bv = load bfloat, ptr %b, align 2
  %af = fpext bfloat %av.merge to float
  %bf = fpext bfloat %bv to float
  %r = call float @llvm.fma.f32(float %af, float %bf, float 1.250000e+00)
  store float %r, ptr %out, align 4
  ret void
}

declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "target-cpu"="sm_100a" "target-features"="+ptx86,+sm_100a" "tune-cpu"="sm_100a" }
