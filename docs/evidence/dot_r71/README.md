# R71: unmap both Q4 language readers before DiT
R70 used the same FL2VA first-frame test without the mapping release and was
cut off by the unchanged 30 GiB RSS safety guard (two samples ~32.48M KiB);
it had no MP4. R71 exercised --unload-te-after-encode. The post-language
task footprint counter fell from 1140 to 69 MiB before DiT; this is distinct
from process RSS. Full run maximum RSS 28093022208 B, physical peak
8679843800 B, wall 92.54 s. External resource polls stayed within limits.
Strata 8080 health response matched exactly before and after, read only.

Native resident IQ1_S base (208 packed projections, 3.64 GiB) plus existing
FL2VA v1 adapter, 1208 adapter calls, six denoise steps, 256x256x22 frames
at 24 fps, H264/AAC, valid decoded frame checksums. No whole-model expansion
or base change. Actual 0/5/11/16/21 strip reviewed: all show colored noise
without a recognizable anchor subject. Engineering resource gate PASS;
visual FAIL and no claim of target-size production readiness.

verify_pika_basis.py is an independent 16-target local asset sample. Ref2VA
v1 and Comfy A rows are equal in orientation, not related by another Walsh
transform (cos 1.0 direct, 0.025-0.0975 rotated). This does not prove
absolute basis or FL2VA compatibility; investigate FC1 ordering separately.
