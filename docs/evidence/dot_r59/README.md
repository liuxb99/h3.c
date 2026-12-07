# Dot R59 — compact Mac Metal checkpoint (2026-12-07)
 
Branch `rd/dot-h3c-metal` starts from `lead_r40` commit `d746173dbd2866eb3e852c461caf33a2def7d346`. The reference R58 production clip used a different 34 GB folded ConvRot INT8 path; its 1344×768×124 success is not a compact GGUF result. This independent worktree reused existing model files and did not touch Strata 8080 beyond local read-only health probes.

## Conditioning-only fix and real negative-trunk test — PASS
The CLI documented that `--dump-cond` exports and exits; old code continued after a successful write into DiT load. With `H3_GGUF_MODEL=1` the local original command failed with exit 1 on the literal filename, even though Q4 TE produced a valid conditioning file. The CLI now explicitly asks the engine for a successful zero-frame return after writing conditioning, using the normal cleanup for the mapped TE. Library clients can still request dump plus full generation. No new DiT or VAE is initialized on this option.

Device: Mac Studio Metal. Existing Q4_K_M GGUF loader attached 707 tensor mappings, in 16,384-element chunks. The conditioning-only regression deliberately pointed the DiT at a nonexistent file and asserted that the Q4 export exits 0, renders no MP4, and never reaches the DiT precompute. See `q4_cond_only.receipt.txt` for wall/footprint and verification. It includes no BF16 or FP16 full-model materialization.

## Compact native smoke — playable, visual FAIL
Existing `minimax_h3_fl2va_pruned-IQ1_S.gguf`: 4,062,866,976 byte file, 208 packed projections, 3.64 GiB packed Metal binding. No full precision trunk. The similar-looking 40,225,714,208-byte `...IQ1_S_pikaflex_trueplain.gguf` has **zero** IQ1_S tensors according to its header and was not used. Direct feed of an expanded GGUF is outside the compact experiment.

448×256, 22 decoded frames, 24 fps, H.264 with AAC, six Euler steps using the existing Pika Flex **sigma knots only**, no adapter, no SelfLift. Bridge scene prompt, seed 7, Q4 TE 50-layer raw conditioning. The archived smoke was generated with a local candidate using shared Metal output to avoid the F32 host copy; scratch parity A/B on the exact same cached Q4 conditioning is pending and that scratch source is not part of the conditioning-only commit. Original IQ1_S binding remained identity (no row permutation) with verified R41 plain-thirds readers; did not change QKV layout.

- 293.36 s measured replay / DiT / VAE / mux; RSS 13,795,524,608 bytes; peak physical footprint 10,408,756,816 bytes. No swap growth or observed health-response change; no service controls.
- MP4 SHA256 `c5b1c3771b57b750c021eca52e0d49281c0a6c20af3abcb5f411873163d5a979`.
- Inspected frames 0, 10, 21: colored geometric noise with no depicted bridge, and periodic jumps in adjacent-frame changes. Do not promote. All 22 frames are decoded; metrics alone do not imply continuity.
- The rebuilt general suite hit the pre-existing 50-step audio sigma tolerance at `tests/test_h3.c:102`. A small harness compiling original `d746173:h3_host.c` reproduced the one-ULP discrepancy; no global test PASS claimed.

## Run and next checkpoint
`make -j 4 h3`, then `bash docs/evidence/dot_r59/run_compact.sh NEW_OUTPUT_DIRECTORY` from this worktree. It runs serially, stops its own process if resource/health checks fail, records actual ffprobe and timing, and uses existing model paths. The script syntax was checked; its two component commands were exercised in separate guarded runs. No model file is bundled. Next close scratch A/B before claiming equivalence, then test compatible low-rank activation delta with frozen packed base and matching adapter variant. Evaluate true GPU activation bridge for speed. Scale resolution and duration only after content continuity clears a visual gate.
