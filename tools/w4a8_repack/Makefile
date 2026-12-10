# Spark R04-C W4A8 repack tool and portable parity tests.
#
#   make test    build and run tests/test_spark_w4a8.c
#   make repack  build the repack tool
#   make bench   repack + reference matmul throughput
CC ?= cc
CFLAGS ?= -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wno-unused-parameter
LDLIBS ?= -lm
LIB := ../../h3_spark_w4a8.c
HEADER := ../../h3_spark_w4a8.h
OUT := out

.PHONY: all test repack bench clean
all: repack test

$(OUT):
	mkdir -p $(OUT)

$(OUT)/test_spark_w4a8: ../../tests/test_spark_w4a8.c $(LIB) $(HEADER) | $(OUT)
	$(CC) $(CFLAGS) -I../.. -o $@ ../../tests/test_spark_w4a8.c $(LIB) $(LDLIBS)

$(OUT)/repack: repack.c $(LIB) $(HEADER) | $(OUT)
	$(CC) $(CFLAGS) -I../.. -o $@ repack.c $(LIB) $(LDLIBS)

$(OUT)/bench_w4a8: bench_w4a8.c $(LIB) $(HEADER) | $(OUT)
	$(CC) $(CFLAGS) -I../.. -o $@ bench_w4a8.c $(LIB) $(LDLIBS)

test: $(OUT)/test_spark_w4a8
	./$(OUT)/test_spark_w4a8

repack: $(OUT)/repack

bench: $(OUT)/bench_w4a8
	./$(OUT)/bench_w4a8

clean:
	rm -rf $(OUT)
