# R64: pinned source canvas, compact Ref2VA pilot

The same production-source replay completed on the original packed IQ1_S model. The typed H3C1 source canvas is independently checked (896x1152 and 96768 video elements). This diagnostic flag is opt-in; malformed dimensions and incompatible row counts fail before video output.

Actual 448x256, 22 frames, 24 fps, six-step H.264/AAC output: 401.73 s including decode/mux, 10,617,997,432 bytes peak physical footprint, 24,220,991,488 bytes max RSS. The 3.64 GiB packed projection store was not expanded to full BF16/FP16. Strata 8080 health response was byte-identical before and after; swap used went down 8 MiB.

**Visual FAIL:** first, middle and last frames are multicolored noise, without a coherent subject. This rules out missing ordered reference or output-sized reference layout as the sole explanation. This is not an INT8 production result. Next compare actual checkpoint lineage and matched intermediate semantics, not another pilot with only dimensions or gains varied.
