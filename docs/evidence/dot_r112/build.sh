#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
SRC="$HOME/tools/stable-diffusion.cpp"
test "$(git -C "$SRC" rev-parse HEAD)" = e239e4b0fd3de49834cec67031a44796ca465abc
B="$SRC/build/ggml/src"
OUT=.local-r112-ggml
mkdir "$OUT"
make -j2 h3_gguf.o h3_gguf_metal.o scripts/iq1s_cpu_ref_lib.o
clang -O3 -std=c11 -Wall -Wextra -I. -I"$SRC/ggml/include" \
 tests/test_dot_r112_ggml_iq1s.c -c -o "$OUT/probe.o"
clang++ -o "$OUT/probe" "$OUT/probe.o" h3_gguf.o h3_gguf_metal.o scripts/iq1s_cpu_ref_lib.o \
 "$B/libggml.a" "$B/ggml-metal/libggml-metal.a" "$B/ggml-blas/libggml-blas.a" \
 "$B/libggml-cpu.a" "$B/libggml-base.a" \
 -framework Foundation -framework Metal -framework MetalKit -framework Accelerate \
 -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph
