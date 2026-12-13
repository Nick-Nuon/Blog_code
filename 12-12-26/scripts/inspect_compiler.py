#!/usr/bin/env python3
"""Print compiler metadata and paths to preserved R12 PTX/SASS artifacts."""
import argparse
import hashlib
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=35)
    parser.add_argument("--show-ptx", action="store_true")
    parser.add_argument("--show-sass", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    frames = args.frames
    qkv = torch.empty((frames * 24 * 42, 3, 56, 128), device=device,
                      dtype=torch.bfloat16)
    weight = torch.empty((7168, 1, 5, 5), device=device, dtype=torch.bfloat16)
    output = torch.empty((frames, 24 * 42, 7168), device=device,
                         dtype=torch.bfloat16)
    compiled = bench._register_window_5x5.warmup(
        qkv[:, 1], weight, output, 24, 42, 7168, qkv[:, 1].stride(0),
        12, 2, 3, 32, grid=(frames * 14, 224), num_warps=2,
        num_stages=1, maxnreg=128)

    cubin = compiled.asm["cubin"]
    print("Triton")
    print(f"  registers={compiled.n_regs} spills={compiled.n_spills}")
    print(f"  asm keys={sorted(compiled.asm)}")
    print(f"  cubin sha256={hashlib.sha256(cubin).hexdigest()}")
    for key in ("ptx", "ttir", "ttgir", "llir", "llvmir"):
        if key in compiled.asm:
            print(f"  {key}: exposed by this Triton build")
            if key == "ptx" and args.show_ptx:
                print(compiled.asm[key])

    for label, directory in (
        ("Mojo inline PTX", bench.ROOT / "kernels/mojo_inline"),
        ("Mojo masked_load", bench.ROOT / "kernels/mojo_masked"),
    ):
        cubin_path = directory / ("r12_sm100a.cubin" if label == "Mojo inline PTX" else "kernel.cubin")
        ptx_path, sass_path = directory / "kernel.ptx", directory / "kernel.sass"
        print(label)
        print(f"  cubin={cubin_path} sha256={hashlib.sha256(cubin_path.read_bytes()).hexdigest()}")
        print(f"  PTX={ptx_path}")
        print(f"  SASS={sass_path}")
        print(f"  ptxas={directory / 'ptxas.txt'}")
        if args.show_ptx:
            print(ptx_path.read_text())
        if args.show_sass:
            print(sass_path.read_text())


if __name__ == "__main__":
    main()
