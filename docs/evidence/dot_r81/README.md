# R81 — shared Metal BF16 activation view

H3_PACKED_BF16_HOST_VIEW=1 avoids allocating one per-stage BF16 host scratch and eliminates the input and output BF16 copies. The CPU reads the shared producer only after its command chain drained and writes the output before encoding any consumer. F32 widening, packed IQ1_S multiplication, adapter, BF16 RNE and weight files are unchanged. The default path is unchanged. The opt-in view is dtype/extent checked. In-place input/output is safe here because widening completes before any output is written. Does not eliminate the F32 upload or claim a faster kernel.

Repeat the same R80 pilot and capture audit. Compare packed GPU output and final BF16 to the CPU reference using each run's own activations. Don't treat cross-process hash changes as a difference caused by this option: R80 control repeats themselves had different hashes. Use cold/warm and allocator comparisons only qualitatively at this scale.

    bash docs/evidence/dot_r81/replay.sh
    H3_R80_OUT="$PWD/.local-r81-bf16-host-view" bash docs/evidence/dot_r80/audit.sh

Actual Mac pilot 256×256 H.264/AAC, 22 frames at 24 fps. Opened frames 0, 5, 11, 16 and 21: no coherent scene, **Visual FAIL**. FC1 scratch removed 40,427,520 bytes; avoided input and output copies of 7,580,160 and 40,427,520 bytes. This is an instrumented per-stage allocation result, not a process peak or speed claim. Wall was 93.88 s versus 90.43 s in an R80 repeat; not a speed pass. The bounded live audit remains consistent with independent packed CPU arithmetic. Identical 8080 health; no service control.
