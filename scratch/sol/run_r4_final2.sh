#!/bin/bash
# h3-R4finish run4: 3-way evidence (Metal fused vs sd.cpp oracle vs CPU ref),
# 532-tensor scan, negative paths, bench x2, bf16 regression.
set -u
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c || exit 1
MODEL="/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
EV=docs/evidence/r4_metal_iq1s_20261128
BENCH=$(cat scratch/sol/bench_name.txt)
STAGES="$EV/stage_rc.txt"; mkdir -p "$EV"; : > "$STAGES"

# --- memory gate: swap used must be < 25G before any Metal work ---
sysctl vm.swapusage > "$EV/mem_before.txt"
memory_pressure -Q | head -3 >> "$EV/mem_before.txt"
SWAP_USED=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
echo "swap used MB: $SWAP_USED"
python3 -c "import sys; sys.exit(0 if float('$SWAP_USED') < 25600 else 1)" || {
    echo "ABORT: swap > 25G" | tee -a "$STAGES"; exit 3; }

rm -f "$EV"/oracle_*.bin "$EV"/oracle_meta.jsonl 2>/dev/null
echo "[stage select]"
./h3_gguf_metal_tests --gguf "$MODEL" --out-dir "$EV" --select-only \
    > "$EV/select_run.log" 2>&1
echo "select rc=$?" | tee -a "$STAGES"
wc -l "$EV/select.txt" >> "$EV/select_run.log"

echo "[stage oracle metal]"
./h3_gguf_oracle --mode metal --gguf "$MODEL" --select "$EV/select.txt" \
    --out-dir "$EV" --tokens 512 --bench-name "$BENCH" --warmup 3 --iters 20 \
    > "$EV/oracle_metal.log" 2>&1
echo "oracle_metal rc=$?" | tee -a "$STAGES"

echo "[stage oracle cpu]"
./h3_gguf_oracle --mode cpu --gguf "$MODEL" --select "$EV/select.txt" \
    --out-dir "$EV" --tokens 512 --bench-name "$BENCH" --warmup 3 --iters 20 \
    > "$EV/oracle_cpu.log" 2>&1
echo "oracle_cpu rc=$?" | tee -a "$STAGES"

echo "[stage main test]"
./h3_gguf_metal_tests --gguf "$MODEL" --out-dir "$EV" --tokens 512 \
    > "$EV/test_run.log" 2>&1
echo "test rc=$?" | tee -a "$STAGES"

echo "[stage bf16 regression]"
make h3_bf16_tests >> "$EV/bf16_regression.log" 2>&1 && \
    ./h3_bf16_tests >> "$EV/bf16_regression.log" 2>&1
echo "bf16 rc=$?" | tee -a "$STAGES"

sysctl vm.swapusage > "$EV/mem_after.txt"
memory_pressure -Q | head -3 >> "$EV/mem_after.txt"
echo "[stage sha]"
shasum -a 256 "$MODEL" > "$EV/model_sha256.txt" 2>&1
echo "sha rc=$?" | tee -a "$STAGES"

git rev-parse HEAD > "$EV/git_stamp.txt" 2>&1
git status --porcelain >> "$EV/git_stamp.txt" 2>&1
echo "[done]"
cat "$STAGES"
