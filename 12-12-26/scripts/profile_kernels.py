#!/usr/bin/env python3
"""Write unparsed PyTorch Profiler traces for each R12 kernel."""
import argparse
from pathlib import Path
import sys

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=35)
    parser.add_argument("--launches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=106)
    parser.add_argument("--output", type=Path, default=ROOT / "profiles")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    bench.inline.preload(device)
    bench.masked.preload(device)
    qkv = torch.randn((args.frames * 24 * 42, 3, 56, 128), device=device,
                      dtype=torch.bfloat16)
    weight = torch.randn((7168, 1, 5, 5), device=device, dtype=torch.bfloat16) * 0.04
    args.output.mkdir(parents=True, exist_ok=True)

    for name in ("triton", "mojo_inline_ptx", "mojo_masked_load"):
        bench.launch(name, qkv[:, 1], weight,
                     torch.empty((args.frames, 24 * 42, 7168), device=device,
                                 dtype=torch.bfloat16), args.frames)
    torch.cuda.synchronize(device)

    for name in ("triton", "mojo_inline_ptx", "mojo_masked_load"):
        output = torch.empty((args.frames, 24 * 42, 7168), device=device,
                             dtype=torch.bfloat16)
        trace = args.output / f"{args.frames}_{name}.json"
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.launches):
                bench.launch(name, qkv[:, 1], weight, output, args.frames)
            torch.cuda.synchronize(device)
        prof.export_chrome_trace(str(trace))
        print(trace)


if __name__ == "__main__":
    main()
