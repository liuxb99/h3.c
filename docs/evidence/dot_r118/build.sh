#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
SRC="$HOME/tools/stable-diffusion.cpp"
test "$(git -C "$SRC" rev-parse HEAD)" = e239e4b0fd3de49834cec67031a44796ca465abc
B="$SRC/build/ggml/src"
E=.local-r118-bin
mkdir -p "$E"
make -j3 h3
clang -O3 -fno-objc-arc -Wno-deprecated-declarations -I"$SRC/ggml/include" \
  -DH3_EXPERIMENT_GGML_MM -c h3_gguf_metal.m -o "$E/gguf.o"
cat > "$E/objects.mk" <<'MK'
.PHONY: r113_objects
r113_objects:
	@printf '%s\n' $(CLI_OBJ) $(filter-out h3_gguf_metal.o,$(LIB_OBJ))
MK
make -s -f Makefile -f "$E/objects.mk" r113_objects > "$E/objects.txt"
OBJS=()
while IFS= read -r a; do OBJS+=("$a"); done < "$E/objects.txt"
clang++ -o "$E/h3" "$E/gguf.o" "${OBJS[@]}" \
 "$B/libggml.a" "$B/ggml-metal/libggml-metal.a" "$B/ggml-blas/libggml-blas.a" \
 "$B/libggml-cpu.a" "$B/libggml-base.a" \
 -framework Foundation -framework Metal -framework MetalKit -framework Accelerate \
 -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -licucore -lm
