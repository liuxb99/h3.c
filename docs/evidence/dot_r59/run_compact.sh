#!/bin/bash
# Mac one-shot compact regression: existing Q4 TE, original IQ1_S, six knots.
# No Pika adapter application in this test. Use a fresh output directory.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
E=${1:?usage: run_compact.sh NEW_OUTPUT_DIRECTORY}
E="$(cd "$(dirname "$E")" && pwd)/$(basename "$E")"
mkdir "$E"
MODEL=${H3_MODEL_ROOT:-/Volumes/SSD2T/models/MiniMax-H3-h3c-built}
GGUF=${H3_MODEL_GGUF_ROOT:-/Volumes/SSD2T/models/MiniMax-H3-gguf}
DIT="$GGUF/minimax_h3_fl2va_pruned-IQ1_S.gguf"
TE="$GGUF/TE/minimax_h3_te_qwen3vl-q4_k_m.gguf"
H3="${H3_TEST_BINARY:-./h3}"
test -r "$DIT" && test -r "$TE" && test -x "$H3"
P='A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light'
unset H3_NATIVE_INT8 H3_LORA H3_GGUF_QKV_LAYOUT
export H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 H3_COND_MANIFEST_HASH=off
export H3_SIGMA_VIDEO_CSV='1,0.972972973,0.923076923,0.8,0.571428571,0.333333333'
health() { curl -fsS --max-time 5 http://127.0.0.1:8080/health; }
health > "$E/strata_before.json"
sysctl vm.swapusage > "$E/swap_before.txt"
trap 'health > "$E/strata_after.json" || true; sysctl vm.swapusage > "$E/swap_after.txt"' EXIT
run_checked() {
    local tag="$1" tp free alive bad=0 rc=0 child
    shift
    /usr/bin/time -l "$@" > "$E/$tag.log" 2>&1 &
    tp=$!
    while kill -0 "$tp" 2>/dev/null; do
        free=$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')
        alive=0; health > "$E/strata_latest.json" && alive=1
        child=$(pgrep -P "$tp" -x h3 || true)
        printf '%s free=%s health=%s child=%s\n' "$(date -u +%FT%TZ)" "${free:-unknown}" "$alive" "$child" >> "$E/resource.log"
        if [[ "$alive" == 0 || "${free:-0}" -lt 28 ]]; then bad=$((bad+1)); else bad=0; fi
        if (( bad >= 2 )); then
            [[ "$child" =~ ^[0-9]+$ ]] && kill -TERM "$child" || true
            wait "$tp" || true
            echo ABORTED > "$E/$tag.exit"
            return 1
        fi
        sleep 6
    done
    wait "$tp" || rc=$?
    printf '%s\n' "$rc" > "$E/$tag.exit"
    return "$rc"
}
args=(-d "$MODEL" -p "$P" --width 448 --height 256 --frames 22 --steps 6 --seed 7)
# Missing trunk tests that cond-only exits without touching its DiT.
run_checked te_q4 env H3_TE_GGUF_DIR="$TE" H3_GGUF_MODEL="$E/absent-trunk.gguf" "$H3" "${args[@]}" --dump-cond "$E/te_q4.cond" -o "$E/unchanged.mp4"
test -s "$E/te_q4.cond" && test ! -e "$E/unchanged.mp4"
if grep -aEq 'IQ1_S weights resident|^h3: sigma schedule|refine text|precompute AdaLN' "$E/te_q4.log"; then exit 1; fi
run_checked iq1s6 "$H3" "${args[@]}" --gguf "$DIT" --cond-file "$E/te_q4.cond" -o "$E/iq1s6.mp4"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json "$E/iq1s6.mp4" > "$E/ffprobe.json"
ffmpeg -v error -i "$E/iq1s6.mp4" -vf "select='eq(n,0)+eq(n,10)+eq(n,21)',tile=3x1" -frames:v 1 "$E/strip.png"
shasum -a 256 "$E/iq1s6.mp4" "$E/te_q4.cond" "$E/strip.png" > "$E/SHA256SUMS"
health > "$E/strata_after.json"
cmp "$E/strata_before.json" "$E/strata_after.json"
