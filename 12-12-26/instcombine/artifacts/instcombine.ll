; ModuleID = 'r12_bf16_fma.ll'
source_filename = "r12_bf16_fma.ll"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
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

load_a:                                           ; preds = %entry
  %av = load bfloat, ptr %a, align 2
  %0 = fpext bfloat %av to float
  br label %join

zero:                                             ; preds = %entry
  br label %join

join:                                             ; preds = %zero, %load_a
  %av.merge = phi float [ %0, %load_a ], [ 0.000000e+00, %zero ]
  %bv = load bfloat, ptr %b, align 2
  %bf = fpext bfloat %bv to float
  %r = call float @llvm.fma.f32(float %av.merge, float %bf, float 1.250000e+00)
  store float %r, ptr %out, align 4
  ret void
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fma.f32(float, float, float) #1

attributes #0 = { "target-cpu"="sm_100a" "target-features"="+ptx86,+sm_100a" "tune-cpu"="sm_100a" }
attributes #1 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
