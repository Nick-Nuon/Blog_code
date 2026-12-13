#!/usr/bin/env sh
set -eu

# Run from any directory. Tool versions used for the saved artifacts: LLVM 23.1.5.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"
mkdir -p artifacts

/usr/bin/opt --version > artifacts/tool_versions.txt 2>&1
/usr/bin/llc --version >> artifacts/tool_versions.txt 2>&1

/usr/bin/opt -passes=verify -disable-output r12_bf16_fma.ll

/usr/bin/opt \
  -passes=instcombine \
  -verify-each \
  -print-before=instcombine \
  -print-after=instcombine \
  -S r12_bf16_fma.ll \
  -o artifacts/instcombine.ll \
  2> artifacts/instcombine_before_after.txt

/usr/bin/llc -O=0 -march=nvptx64 -mcpu=sm_100a -mattr=+ptx86 \
  -o artifacts/original.ptx r12_bf16_fma.ll

/usr/bin/llc -O=0 -march=nvptx64 -mcpu=sm_100a -mattr=+ptx86 \
  -o artifacts/instcombine.ptx artifacts/instcombine.ll

sha256sum r12_bf16_fma.ll artifacts/instcombine.ll \
  artifacts/instcombine_before_after.txt artifacts/original.ptx \
  artifacts/instcombine.ptx > artifacts/SHA256SUMS
