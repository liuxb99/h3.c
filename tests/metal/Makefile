# Host-side checks for the Spark R03-B Metal prototypes.
#
# These run anywhere a C compiler and Python 3 exist (verified on the Android
# Ubuntu host). They do not compile Metal; see docs/spark/R03_METAL_BACKENDS.md
# for the Mac-side commands.

CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
HEADERS := proto_common.h paged_attention_ref.h dequant_ref.h
SOURCES := paged_attention_ref.c dequant_ref.c test_protos.c

.PHONY: all test lint clean

all: test_protos

test_protos: $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SOURCES) -lm

lint:
	python3 lint_shaders.py

test: test_protos lint
	./test_protos

clean:
	rm -f test_protos
