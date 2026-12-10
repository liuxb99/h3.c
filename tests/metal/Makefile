# Host-side checks for the Spark R03-B Metal prototypes.
#
# These run anywhere a C compiler and Python 3 exist (verified on the Android
# Ubuntu host). They do not compile Metal; see docs/spark/R03_METAL_BACKENDS.md
# for the Mac-side commands.

CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
HEADERS := proto_common.h paged_attention_ref.h dequant_ref.h
SOURCES := paged_attention_ref.c dequant_ref.c test_protos.c

.PHONY: all test lint probe clean

all: test_protos

test_protos: $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SOURCES) -lm

lint:
	python3 lint_shaders.py

test: test_protos lint
	./test_protos

# Mac-only: validates the GPU kernel against the CPU reference. The Android
# host has no Metal toolchain and no Objective-C runtime.
ifeq ($(shell uname -s),Darwin)
probe: probe_sdpa_v2
probe_sdpa_v2: probe_sdpa_v2.mm paged_attention_ref.c paged_attention_ref.h \
               proto_common.h ../../h3_spark_sdpa.h
	$(CC) -O2 -fobjc-arc -I../.. -framework Foundation -framework Metal \
		probe_sdpa_v2.mm paged_attention_ref.c -o $@
else
probe:
	@echo "skip: the Metal probe needs a Mac (no Metal toolchain on this host)"
endif

clean:
	rm -f test_protos probe_sdpa_v2
