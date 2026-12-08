CC := clang
AR := ar
CFLAGS := -std=c11 -O3 -MMD -MP -Wall -Wextra -Wpedantic -Wshadow \
	-Wconversion -Wno-sign-conversion -D_DARWIN_C_SOURCE
OBJCFLAGS := $(CFLAGS) -fobjc-arc
# h3_gguf_metal.m opts out of -fobjc-arc: manual retain/release with
# create-rule ownership across goto cleanup paths (see file header).
OBJCFLAGS_NOARC := $(CFLAGS)
CXX := clang++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra
# sd.cpp fork ggml build, used only by the R4 oracle tool.
SDCPP ?= $(HOME)/tools/stable-diffusion.cpp
GGML_INC := $(SDCPP)/ggml/include
GGML_LIBDIR := $(SDCPP)/build/ggml/src
FRAMEWORKS := -framework Foundation -framework Metal \
	-framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph \
	-framework Accelerate
LDLIBS := $(FRAMEWORKS) -licucore -lm

LIB_C := h3.c h3_host.c h3_gguf.c h3_safetensors.c h3_weights.c h3_text_encoder.c \
	h3_te_gguf.c h3_dit_schedule.c h3_dit.c

LIB_C += h3_video_vae.c h3_video_encoder.c h3_audio_vae.c h3_ffmpeg.c \
		h3_terminal.c h3_vision_encoder.c h3_multimodal.c h3_cond_io.c

# R52: runtime Pika Flex LoRA fold (opt-in via H3_LORA; unset = identical
# to the pre-R52 load path).
LIB_C += h3_lora.c

# R5b: GGUF -> engine weight binding + type dispatcher (opt-in at runtime
# via H3_GGUF_MODEL; linking it into the lib does not run it by default).
LIB_C += h3_dit_gguf.c

# R5b: R3 IQ1_S CPU reference dequant compiled as a link-able lib object
# (name-renamed so scripts/iq1s_cpu_ref.c keeps its standalone main
# contract used by the R3 evidence tool).  h3_dit_gguf.c calls it for
# bit-exact iq1_s -> f32 expansion.
scripts/iq1s_cpu_ref_lib.o: scripts/iq1s_cpu_ref.c h3_gguf.h
	$(CC) -std=c11 -O2 -I. -DH3_IQ1S_REF_LIB \
		-Diq1s_dequant_blocks_ref=h3_gguf_iq1s_dequant_blocks_ref \
		-c $< -o $@
LIB_M := h3_metal.m h3_gpu.m h3_tokenizer.m
LIB_M_NOARC := h3_gguf_metal.m
LIB_OBJ := $(LIB_C:.c=.o) $(LIB_M:.m=.o) $(LIB_M_NOARC:.m=.o) scripts/iq1s_cpu_ref_lib.o
CLI_OBJ := main.o h3_cli.o linenoise.o

# ---- R5b: GGUF engine wiring acceptance ----
# CPU-side checks: registry/dispatcher census + wiring test + the
# block-0 linear-chain forward vs the sd.cpp ggml CPU oracle.  Build only
# by default through the tool targets; the acceptance runs are invoked by
# hand (make -j is banned on this box, the 8080 engine runs alongside).
h3_dit_gguf_tests: tests/test_dit_gguf_wiring.o $(LIB_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

# ---- R08: GGUF -> f32 dequant dumper for the NumPy oracle emulation ----
tools/h3_gguf_dump.o: tools/h3_gguf_dump.c h3_gguf.h h3_dit_gguf.h
	$(CC) $(CFLAGS) -I. -c $< -o $@

h3_gguf_dump: tools/h3_gguf_dump.o $(LIB_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

tools/h3_adaln_fold_probe.o: tools/h3_adaln_fold_probe.c h3_dit_gguf.h
	$(CC) $(CFLAGS) -I. -c $< -o $@

h3_adaln_fold_probe: tools/h3_adaln_fold_probe.o $(LIB_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

h3_iq1s_row_probe: tools/h3_iq1s_row_probe.c h3_gguf.o scripts/iq1s_cpu_ref_lib.o
	$(CC) $(CFLAGS) -I. $(filter %.c %.o,$^) -o $@ -lm

scripts/r5b_block0_forward.o: scripts/r5b_block0_forward.cpp h3_gguf.h h3_dit_gguf.h
	$(CXX) $(CXXFLAGS) -I. -I$(GGML_INC) -c $< -o $@

scripts/r5b_metal_probe.o: scripts/r5b_metal_probe.cpp h3_gguf.h h3_dit_gguf.h h3_gguf_metal.h
	$(CXX) $(CXXFLAGS) -I. -I$(GGML_INC) -c $< -o $@

h3_r5b_forward: scripts/r5b_block0_forward.o $(LIB_OBJ)
	$(CXX) $^ -L$(GGML_LIBDIR) -L$(GGML_LIBDIR)/ggml-metal \
		-L$(GGML_LIBDIR)/ggml-blas \
		-lggml-metal -lggml -lggml-cpu -lggml-blas -lggml-base \
		$(LDLIBS) -lc++ -o $@

# Metal-phase forward probe through the engine's GGUF binding: builds an
# R4-dispatchable act tensor, dispatches every IQ1_S block-0 matmul
# through the engine binding, compares against the ggml CPU oracle on the
# same tensors.  GPU work: check memory_pressure first (engine RSS ~70G).
h3_r5b_metal_probe: scripts/r5b_metal_probe.o $(LIB_OBJ)
	$(CXX) $^ -L$(GGML_LIBDIR) -L$(GGML_LIBDIR)/ggml-metal \
		-L$(GGML_LIBDIR)/ggml-blas \
		-lggml-metal -lggml -lggml-cpu -lggml-blas -lggml-base \
		$(LDLIBS) -lc++ -o $@

.PHONY: all test parity real-parity clean

all: h3 libh3.a

h3: $(CLI_OBJ) $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

libh3.a: $(LIB_OBJ)
	$(AR) rcs $@ $^

h3_tests: tests/test_h3.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_metal_tests: tests/test_metal.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_native_rotquant_tests: tests/test_native_rotquant.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_bf16_tests: tests/test_bf16.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_native_loader_tests: tests/test_native_loader.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_gguf_tests: tests/test_gguf_loader.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_q4k_packed_metal_test: tests/test_q4k_packed_metal.o $(LIB_OBJ)
	$(CC) -o $@ $(filter %.o,$^) $(LDLIBS)

h3_gguf_metal_tests: tests/test_gguf_metal.o $(LIB_OBJ)
	# libggml-base supplies the fork's golden dequantize_row_iq1_s that the
	# embedded R3 reference (scripts/iq1s_cpu_ref.c main golden leg) needs.
	$(CC) -o $@ $^ $(LDLIBS) -L$(GGML_LIBDIR) -lggml-base -lc++

h3_gguf_metal.o: h3_gguf_metal.m
	$(CC) $(OBJCFLAGS_NOARC) -I. -c $< -o $@

# 3-way oracle: run selected tensors through the sd.cpp fork ggml mul_mat
# (metal + cpu).  Requires the sd.cpp checkout with a cmake build; adjust
# SDCPP= on the make command line if the checkout lives elsewhere.
scripts/sdcpp_ggml_oracle.o: scripts/sdcpp_ggml_oracle.cpp
	$(CXX) $(CXXFLAGS) -I. -I$(GGML_INC) -c $< -o $@

h3_gguf_oracle: scripts/sdcpp_ggml_oracle.o h3_gguf.o
	$(CXX) -o $@ $^ -L$(GGML_LIBDIR) -L$(GGML_LIBDIR)/ggml-metal \
	-L$(GGML_LIBDIR)/ggml-blas \
	-lggml-metal -lggml -lggml-cpu -lggml-blas -lggml-base \
	$(FRAMEWORKS) -licucore -lc++ -lm

h3_tokenizer_tests: tests/test_tokenizer.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_text_tests: tests/test_text_metal.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_audio_gpu_tests: tests/test_audio_gpu.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_audio_vae_test: tests/test_real_audio_vae.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_audio_encoder_test: tests/test_real_audio_encoder.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_av_mux_test: tests/test_av_mux.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_video_encoder_test: tests/test_real_video_encoder.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_qwen_vision_test: tests/test_real_qwen_vision.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_multimodal_text_test: tests/test_real_multimodal_text.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_ref_video_text_test: tests/test_real_ref_video_text.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_prompt_test: tests/test_real_prompt.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_dit_block_test: tests/test_real_dit_block.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_dit_schedule_test: tests/test_real_dit_schedule.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_real_dit_test: tests/test_real_dit.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_semantic_dit_test: tests/test_semantic_dit.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_dit_bench: tests/bench_dit.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

harness_forward: tests/bench_dit.o $(LIB_OBJ)
	./tests/bench_dit --forward --model-dir /Volumes/SSD2T/models/MiniMax-H3-comfy-int8/FL2VA/transformer --shaders /Users/cyliu99/AI/h3c_mac_20261125/h3c/metal/h3_shaders.metal --width 128 --height 128 --frames 1 --steps 1 --seed 1 $(HARNESS_ARGS)

h3_dit_bench_864: tests/bench_dit_864.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

tests/bench_dit_864.o: tests/bench_dit.c
	$(CC) $(CFLAGS) -I. -DH3_BENCH_LATENT_H=30 \
		-DH3_BENCH_LATENT_W=54 -c $< -o $@

h3_real_video_vae_test: tests/test_real_video_vae.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_semantic_vae_test: tests/test_semantic_vae.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_stream_video_vae_test: tests/test_stream_video_vae.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

test: h3_tests h3_metal_tests h3_bf16_tests h3_tokenizer_tests h3_text_tests \
	h3_audio_gpu_tests h3_real_audio_vae_test h3_real_audio_encoder_test \
	h3_av_mux_test \
	h3_real_video_encoder_test h3_real_qwen_vision_test \
	h3_real_multimodal_text_test h3_real_ref_video_text_test

	./h3_tests
	@if test -f misc/fixtures/h3_dit.safetensors && \
	         test -f misc/fixtures/h3_dit_bf16.safetensors; then \
		./h3_metal_tests misc/fixtures/h3_dit.safetensors; \
		./h3_bf16_tests misc/fixtures/h3_dit_bf16.safetensors; \
	else \
		echo "skip: MLX toy-block fixtures are not installed"; \
	fi
	@if test -f MiniMax-H3/tokenizer/tokenizer.json; then \
		./h3_tokenizer_tests MiniMax-H3/tokenizer/tokenizer.json; \
	else \
		echo "skip: released tokenizer is not installed"; \
	fi
	@if test -f misc/fixtures/h3_text_bf16.safetensors; then \
		./h3_text_tests misc/fixtures/h3_text_bf16.safetensors; \
	else \
		echo "skip: MLX Qwen fixture is not installed"; \
	fi
	./h3_audio_gpu_tests
	@if test -f MiniMax-H3/FL2VA/audio_vae/model.safetensors && \
	         test -f misc/fixtures/h3_real_audio_vae_37.safetensors; then \
		./h3_real_audio_vae_test; \
	else \
		echo "skip: released AudioVAE weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/audio_vae/model.safetensors && \
	         test -f misc/fixtures/h3_real_audio_encoder_64000.safetensors; then \
		./h3_real_audio_encoder_test; \
	else \
		echo "skip: released audio encoder weights/fixture are not installed"; \
	fi
	@if command -v ffmpeg >/dev/null 2>&1; then \
		./h3_av_mux_test; \
	else \
		echo "skip: FFmpeg is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/video_vae/source/model.safetensors && \
	         test -f misc/fixtures/h3_real_video_encoder_256.safetensors; then \
		./h3_real_video_encoder_test; \
	else \
		echo "skip: released visual encoder weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/video_vae/source/model.safetensors && \
	         test -f misc/fixtures/h3_real_video_encoder_video_22x64.safetensors; then \
		./h3_real_video_encoder_test MiniMax-H3 \
			misc/fixtures/h3_real_video_encoder_video_22x64.safetensors; \
	else \
		echo "skip: released reference-video encoder fixture is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/text_encoder/model-00014-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_qwen_vision_64.safetensors; then \
		./h3_real_qwen_vision_test; \
	else \
		echo "skip: released Qwen vision weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/text_encoder/model-00014-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_qwen_vision_video2x64.safetensors; then \
		./h3_real_qwen_vision_test MiniMax-H3 \
			misc/fixtures/h3_real_qwen_vision_video2x64.safetensors; \
	else \
		echo "skip: released Qwen video-pair fixture is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/text_encoder/model-00001-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_multimodal_text_64.safetensors; then \
		./h3_real_multimodal_text_test; \
	else \
		echo "skip: released multimodal Qwen weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/text_encoder/model-00001-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_ref_video_text_64.safetensors; then \
		./h3_real_ref_video_text_test; \
	else \
		echo "skip: Ref2VA video presentation fixture is not installed"; \
	fi

parity: h3_metal_tests h3_bf16_tests h3_text_tests
	./h3_metal_tests misc/fixtures/h3_dit.safetensors
	./h3_bf16_tests misc/fixtures/h3_dit_bf16.safetensors
	./h3_text_tests misc/fixtures/h3_text_bf16.safetensors

real-parity: h3_real_prompt_test h3_real_dit_block_test
	./h3_real_prompt_test MiniMax-H3 misc/fixtures/h3_real_prompt_bf16.safetensors
	./h3_real_dit_block_test MiniMax-H3 misc/fixtures/h3_real_dit_block0_bf16.safetensors

%.o: %.c
	$(CC) $(CFLAGS) -I. -c $< -o $@

%.o: %.m
	$(CC) $(OBJCFLAGS) -I. -c $< -o $@

tests/%.o: tests/%.c
	$(CC) $(CFLAGS) -I. -c $< -o $@

# Loader-only regression: native int8 sidecar metadata against real model
# directories.  Engine's own store code, seconds to run, no GPU.
tests/test_native_loader: tests/test_native_loader.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ tests/test_native_loader.o $(LIB_OBJ) $(LDLIBS)

# GGUF v3 container regression against the pruned IQ1_S asset.  Reader-only,
# no GPU.  Prerequisites stay .o-only: the implicit rule pulls generated .d
# files into $^ and breaks the link (see probe_sidecar note below).
tests/test_gguf_loader: tests/test_gguf_loader.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ tests/test_gguf_loader.o $(LIB_OBJ) $(LDLIBS)

# Vendored from Iris. Keep the main project strict without rewriting this small
# terminal editor for conversion diagnostics unrelated to H3.
linenoise.o: CFLAGS += -Wno-conversion -Wno-variadic-macro-arguments-omitted

-include $(wildcard *.d tests/*.d)

clean:
	rm -f h3 h3_tests h3_metal_tests h3_bf16_tests h3_tokenizer_tests \
		h3_gguf_metal_tests h3_gguf_oracle \
		h3_dit_gguf_tests h3_r5b_forward h3_r5b_metal_probe scripts/iq1s_cpu_ref_lib.o \
		h3_text_tests h3_real_prompt_test h3_real_dit_block_test \
		h3_audio_gpu_tests h3_real_audio_vae_test h3_real_audio_encoder_test \
		h3_av_mux_test \
		h3_real_video_encoder_test h3_real_qwen_vision_test \
		h3_real_multimodal_text_test h3_real_ref_video_text_test \
		h3_real_dit_schedule_test h3_real_dit_test h3_semantic_dit_test \
		h3_real_video_vae_test h3_semantic_vae_test h3_stream_video_vae_test \
	h3_dit_bench h3_dit_bench_864 \
	libh3.a *.o *.d tests/*.o tests/*.d

# Explicit rule: implicit rule pulled SDKSettings.json + headers into $^ via
# the generated .d file, breaking the link (2026-11-28). Keep prerequisites .o-only.
probe_sidecar: probe_sidecar.o h3_weights.o h3_safetensors.o h3_gpu.o
	$(CC) -o $@ $^ $(LDLIBS)

# R10-iter: TE-free conditioning synthesizer (.o-only prerequisites, same
# SDKSettings.json .d pitfall as probe_sidecar above).
cond_synth: tools/cond_synth.o h3_cond_io.o
	$(CC) -o $@ $^ $(LDLIBS)

# R06-loader: TE-GGUF golden + chunked-loader contract UT (CPU-only,
# ~200 MB transient per MI_01; links libggml-base ONLY as the bit-exact
# NEON reference dequantizer — same golden library as MI_01's run:
# Strata's build-metal ggml-base, read-only link, no engine interaction).
GGML_GOLDEN := /Users/cyliu99/AI/Strata-v0.2.13.1/build-metal/ggml/src
tools/te_gguf_ut.o: tools/te_gguf_ut.c h3_gguf.h h3_dit_gguf.h h3_te_gguf.h
	$(CC) $(CFLAGS) -I. -c $< -o $@
te_gguf_ut: tools/te_gguf_ut.o h3_te_gguf.o h3_dit_gguf.o h3_gguf.o \
	h3_safetensors.o h3_gguf_metal.o h3_weights.o scripts/iq1s_cpu_ref_lib.o
	$(CXX) -o $@ $^ -L$(GGML_GOLDEN) -lggml-base $(LDLIBS)

# Bounded native real FL2VA image/latent roundtrip diagnostic.
h3_dot_video_roundtrip: tests/test_dot_video_roundtrip.o $(LIB_OBJ)
	$(CC) -o $@ $^ $(LDLIBS)

h3_dot_r102_vae: tests/test_dot_r102_vae.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

h3_dot_r104_sdpa: tests/test_dot_r104_sdpa.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

h3_dot_r105_rect: tests/test_dot_r105_rect.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

h3_dot_r110_lora_cache: tests/test_dot_r110_lora_cache.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

h3_dot_r121_vae: tests/test_dot_r121_vae.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

h3_dot_r127_video_encode: tests/test_dot_r127_video_encode.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)
