; ModuleID = 'mojo_masked.nvptx.ll'
source_filename = "mojo_masked_repro.mojo"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; Function Attrs: norecurse
define dso_local ptx_kernel void @mojo_masked_repro_masked_Poin6A6AoA6A6A_83b23780d07eecf5(ptr noundef %0, ptr noundef %1, ptr noundef %2) #0 {
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %5 = zext nneg i32 %4 to i64
  %6 = and i64 %5, 1
  %7 = icmp eq i64 %6, 0
  br i1 %7, label %8, label %14

8:                                                ; preds = %3
  %9 = shl nuw nsw i64 %5, 1
  %10 = ptrtoint ptr %0 to i64
  %11 = add i64 %9, %10
  %.cast = inttoptr i64 %11 to ptr
  %12 = load bfloat, ptr %.cast, align 2, !invariant.load !1
  %13 = fpext bfloat %12 to float
  br label %15

14:                                               ; preds = %3
  br label %15

15:                                               ; preds = %14, %8
  %16 = phi float [ 0.000000e+00, %14 ], [ %13, %8 ]
  %17 = getelementptr inbounds nuw [2 x i8], ptr %1, i64 %5
  %18 = load bfloat, ptr %17, align 2
  %19 = getelementptr inbounds nuw [4 x i8], ptr %2, i64 %5
  %20 = fpext bfloat %18 to float
  %21 = call contract float @llvm.fma.f32(float %16, float %20, float 1.250000e+00)
  store float %21, ptr %19, align 4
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
