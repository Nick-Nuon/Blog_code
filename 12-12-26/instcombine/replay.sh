#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d "${TMPDIR:-/tmp}/r12-instcombine.XXXXXXXX")
echo "Replay directory: $out"
cp commands.sh r12_bf16_fma.ll artifacts/mojo_masked.nvptx.ll "$out/"
sh "$out/commands.sh"
for file in instcombine.ll instcombine_before_after.txt original.ptx instcombine.ptx; do
    diff -u "artifacts/$file" "$out/artifacts/$file"
done
echo "Reduced IR, pass dump and PTX match the saved files."

(
    cd "$out"
    /usr/bin/opt -passes=instcombine -verify-each -S \
        -print-before=instcombine -print-after=instcombine \
        mojo_masked.nvptx.ll -o mojo_after.ll 2> mojo_before_after.txt || {
        cat mojo_before_after.txt >&2
        exit 1
    }
    for input in mojo_masked.nvptx mojo_after; do
        /usr/bin/llc -O=0 -march=nvptx64 -mcpu=sm_100a -mattr=+ptx88 \
            "$input.ll" -o "$input.ptx"
    done
)
diff -u artifacts/mojo_after.ll "$out/mojo_after.ll"
check_ops() {
    awk '/^[[:space:]]*(cvt\.f32\.bf16|fma\.rn\.f32(\.bf16)?)[[:space:]]/ {print $1}' "$1" > "$1.ops"
    printf '%s\n' "$2" | diff -u - "$1.ops"
}
check_ops "$out/mojo_masked.nvptx.ptx" 'fma.rn.f32.bf16'
check_ops "$out/mojo_after.ptx" 'cvt.f32.bf16
cvt.f32.bf16
fma.rn.f32'
echo "Mojo IR matches. PTX changed from mixed FMA to two conversions and FP32 FMA."
