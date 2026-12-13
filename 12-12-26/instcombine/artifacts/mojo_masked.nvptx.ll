; ModuleID = '<split-module>'
source_filename = "mojo_masked_repro.mojo"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; Function Attrs: norecurse
define dso_local ptx_kernel void @mojo_masked_repro_masked_Poin6A6AoA6A6A_83b23780d07eecf5(ptr noundef %0, ptr noundef %1, ptr noundef %2) #0 {
  %4 = alloca i64, i64 1, align 8
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %6 = zext i32 %5 to i64
  %7 = and i64 %6, 1
  %8 = icmp eq i64 %7, 0
  %9 = ptrtoint ptr %0 to i64
  %10 = mul i64 %6, 2
  %11 = add i64 %9, %10
  call void @llvm.lifetime.end.p0(ptr %4)
  call void @llvm.lifetime.start.p0(ptr %4)
  store i64 %11, ptr %4, align 8
  %12 = load ptr, ptr %4, align 8
  call void @llvm.lifetime.end.p0(ptr %4)
  br i1 %8, label %13, label %15

13:                                               ; preds = %3
  %14 = load bfloat, ptr %12, align 2, !invariant.load !1
  br label %16

15:                                               ; preds = %3
  br label %16

16:                                               ; preds = %15, %13
  %17 = phi bfloat [ 0.000000e+00, %15 ], [ %14, %13 ]
  %18 = getelementptr inbounds bfloat, ptr %1, i64 %6
  %19 = load bfloat, ptr %18, align 2
  %20 = getelementptr inbounds float, ptr %2, i64 %6
  %21 = fpext bfloat %17 to float
  %22 = fpext bfloat %19 to float
  %23 = call contract float @llvm.fma.f32(float %21, float %22, float 1.250000e+00)
  store float %23, ptr %20, align 4
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fma.f32(float, float, float) #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none)) #3

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none)) #3

attributes #0 = { norecurse "target-cpu"="sm_100a" "target-features"="+ptx88,+sm_100a" "tune-cpu"="sm_100a" }
attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = !{}
