# R127 — real motion as a usable native VAE positive control

R125 used a repeated still, which can be a weak video denoising control.
This experiment uses clip frames 80..101 from the already-archived
lead R52 INT8 production evidence. This process does not run the
external INT8 engine or reload that checkpoint. The original clip
SHA is pinned in the runner. For this isolated test take a fixed
square center crop, resize to 256×256 and run the existing native
FL2VA VAE on the real changing pixels.

```sh
make -j2 h3_dot_r127_video_encode h3_dot_r121_vae
bash docs/evidence/dot_r127/replay.sh
python3 docs/evidence/dot_r127/audit.py .local-r127-motion
```

22 input frames naturally encode to six temporal tokens, while one
native 22-frame decode window requires seven. Two explicit diagnostic
alignments pad three existing frames to produce seven; head repeats
the first frame, tail repeats the last. Neither changes the recorded
source frame interval. At actual decoded positions 0/11/21, same-frame
PSNR is 35.045/35.031/23.283 dB for tail (mean 31.120 dB) and
35.499/22.876/23.634 for head (mean 27.336). Middle head frame
aligns better against source frame 8, confirming the expected lag.
On the source/decoded comparison sheet, rows are real source, tail,
head, and repeated still; the first two native motion decodes keep
the pilot and camera advance, unlike the still control. Tail is the
motion fixture for further model testing; this does not assert perfect
encode/decode of arbitrary clips or motion synthesis by IQ1_S.

Two controlled encodes ran in 8.36 s, max RSS 1,606,156,288 B, peak
footprint 9,405,417,440 B; the instrumented native decode series
completed in 5.42 s, max RSS 10,571,431,936 B, peak footprint
10,986,659,976 B. Strata 8080 and swap byte-identical. The movie
here is an existing known observation for a diagnostic; only real
decoder frames are shown, no new scene generation claim.
