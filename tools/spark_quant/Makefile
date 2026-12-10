# Spark R03-C portable quantization tools.
#
#   make test   build and run the unit tests
#   make bench  build and run the throughput benchmark
#
# Portable C11 + libm; no Metal, no engine objects.
CC ?= cc
CFLAGS ?= -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wno-unused-parameter
LDFLAGS ?=
LDLIBS ?= -lm
OUT := out
LIB := sq_quant.c sq_inventory.c
HEADERS := sq_quant.h sq_inventory.h

.PHONY: all test bench clean

all: test bench

$(OUT):
	mkdir -p $(OUT)

$(OUT)/test_spark_quant: ../../tests/test_spark_quant.c $(LIB) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) -I. -o $@ ../../tests/test_spark_quant.c $(LIB) $(LDFLAGS) $(LDLIBS)

$(OUT)/bench_sq_quant: bench_sq_quant.c $(LIB) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) -I. -o $@ bench_sq_quant.c $(LIB) $(LDFLAGS) $(LDLIBS)

test: $(OUT)/test_spark_quant
	./$(OUT)/test_spark_quant

bench: $(OUT)/bench_sq_quant
	./$(OUT)/bench_sq_quant

clean:
	rm -rf $(OUT)
