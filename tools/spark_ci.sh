#!/usr/bin/env bash
# Spark R04 portable CI runner.
#
# Runs every Android/Linux-testable suite in the merged Spark tree and exits
# non-zero if any of them fails.  It never compiles Metal or runs a model: those
# suites are Mac-only and are listed in docs/spark/R04_ROUND_REPORT.md.
#
# Usage:
#   tools/spark_ci.sh              # run everything
#   tools/spark_ci.sh --list       # list suite names
#   tools/spark_ci.sh --only NAME  # run one suite (repeatable)
#   tools/spark_ci.sh --strict     # treat SKIP as failure too
#
# Environment:
#   CC       C compiler (default: cc)
#   PYTHON   python interpreter (default: python3)
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CC=${CC:-cc}
PYTHON=${PYTHON:-python3}
STRICT=0
ONLY=()

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --list) LIST=1; shift ;;
        --only) [ $# -ge 2 ] || { echo "--only needs a name" >&2; exit 2; }
                ONLY+=("$2"); shift 2 ;;
        --strict) STRICT=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "spark_ci: unknown argument '$1'" >&2; exit 2 ;;
    esac
done

SUITES=(spark-oracle spark-routing metal-protos quant w4a8 w4a8-engine memory-r03 memory-r04 bench-report bench-cli portable-guard)
if [ "${LIST:-0}" -eq 1 ]; then
    printf '%s\n' "${SUITES[@]}"
    exit 0
fi

selected() {
    [ "${#ONLY[@]}" -eq 0 ] && return 0
    local name
    for name in "${ONLY[@]}"; do [ "$name" = "$1" ] && return 0; done
    return 1
}

PASS=0
FAIL=0
SKIP=0
FAILED=()

section() {
    printf '\n==============================================================\n'
    printf '== %s\n' "$*"
    printf '==============================================================\n'
}

run_suite() {
    local name=$1
    local description=$2
    shift 2
    selected "$name" || return 0
    section "$name - $description"
    printf '== command:'
    printf ' %q' "$@"
    printf '\n'
    local start=$SECONDS
    if "$@"; then
        printf '== RESULT: PASS  %s (%ss)\n' "$name" "$((SECONDS - start))"
        PASS=$((PASS + 1))
    else
        local code=$?
        printf '== RESULT: FAIL  %s (exit %s, %ss)\n' "$name" "$code" "$((SECONDS - start))"
        FAIL=$((FAIL + 1))
        FAILED+=("$name")
    fi
}

skip_suite() {
    local name=$1
    local reason=$2
    selected "$name" || return 0
    section "$name - SKIP"
    printf '== SKIP: %s\n' "$reason"
    if [ "$STRICT" -eq 1 ]; then
        FAIL=$((FAIL + 1))
        FAILED+=("$name (skipped)")
    else
        SKIP=$((SKIP + 1))
    fi
}

# A portable-tree guard: the Spark code must not acquire a CUDA/torch
# dependency.  Docs may discuss CUDA; code may not import or call it.
portable_guard() {
    cd "$ROOT" || return 1
    local hits
    hits=$(
        grep -rIn --exclude-dir=.git --exclude-dir=__pycache__ --exclude='*.md' \
            --exclude-dir=out --exclude=spark_ci.sh \
            -iE 'cuda|nvcc|cudnn|torch\.cuda' tools tests h3_spark_sdpa.mm 2>/dev/null |
        grep -v 'contains no CUDA/VRAM numbers' || true
    )
    if [ -n "$hits" ]; then
        printf 'CUDA references in portable code:\n%s\n' "$hits"
        return 1
    fi
    local imports
    imports=$(
        grep -rIn --exclude-dir=.git --exclude-dir=__pycache__ \
            -E '^[[:space:]]*(import|from)[[:space:]]+(torch|cupy|triton)' \
            tools tests 2>/dev/null || true
    )
    if [ -n "$imports" ]; then
        printf 'torch/cupy/triton imports in portable code:\n%s\n' "$imports"
        return 1
    fi
    printf 'no CUDA/torch dependency in portable code\n'
    return 0
}

cd "$ROOT" || exit 1
printf 'spark_ci: root=%s cc=%s python=%s\n' "$ROOT" "$CC" "$PYTHON"

run_suite spark-oracle "KV window, paged eviction and RoLA routing oracle" \
    make CC="$CC" spark-oracle
run_suite spark-routing "step-grid routing-quality oracle (Sol-Attn v2)" \
    make CC="$CC" spark-routing
run_suite metal-protos "Metal CPU references and shader lint" \
    make -C tests/metal CC="$CC" test
run_suite quant "MXFP8/INT8/INT4/GGUF dequant and fused matmul reference" \
    make -C tools/spark_quant CC="$CC" test
run_suite memory-r03 "R03 unified-memory calculator" \
    "$PYTHON" tests/test_r03_memory.py
run_suite memory-r04 "R04 unified-memory calculator and SDPA workspace bounds" \
    "$PYTHON" tests/test_r04_memory.py
run_suite bench-report "spark-bench report engine" \
    "$PYTHON" tests/test_spark_bench_report.py
run_suite bench-cli "spark-bench CLI end to end" \
    bash tests/test_spark_bench.sh
run_suite portable-guard "no CUDA/torch dependency in portable code" \
    portable_guard

if [ -f tools/w4a8_repack/Makefile ]; then
    run_suite w4a8 "W4A8 repack parity" make -C tools/w4a8_repack CC="$CC" test
fi

# The engine-hook test builds against the root Makefile and the engine CFLAGS.
# It caught a real integration defect (off_t/fseeko under -D_DARWIN_C_SOURCE on
# glibc), so it must stay in CI even while it is red.
w4a8_engine() {
    make CC="$CC" h3_w4a8_tests && ./h3_w4a8_tests
}
run_suite w4a8-engine "W4A8 engine hook (root Makefile + binary)" w4a8_engine

printf '\n==============================================================\n'
printf '== spark_ci summary: %d passed, %d failed, %d skipped\n' "$PASS" "$FAIL" "$SKIP"
if [ "$FAIL" -ne 0 ]; then
    printf '== failed suites:\n'
    printf '==   %s\n' "${FAILED[@]}"
    exit 1
fi
exit 0
