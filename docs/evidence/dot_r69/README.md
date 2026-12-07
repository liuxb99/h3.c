# R69: separate Q4 language and native visual front ends

The Qwen TE GGUF maps text weights only. Previously selecting its directory
also redirected media vision weights to it. Keep the original native directory
for the visual encoder and the Q4 GGUF route for language. Applies to still
images and sampled reference video; this acceptance executed the FL2VA
first-frame path, not the Ref2VA multi-media path.

Actual Mac Studio capture-only run: source VAE 2.542 s, Qwen vision 27/27
at 4.075 s, Q4 chunked language to raw layer 50 at 79.924 s. No whole
quantized model widened. 87.27 s wall, 3195369848-byte physical peak,
22190342144-byte max RSS including mmap. After TE release the runtime
reported 1139 MiB resident. Condition contained three tensors, 1244579
payload bytes; file SHA256
6686ddb4ffa626c18c7813791d78c047d54f4ddd88c727ff9482f7313dbdd27c.
Strata health body SHA256
8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
was identical before and after.

Reproduce with make -j4 h3; set H3_TE_GGUF_DIR and H3_PACKED_LORA_ALL to the
first and second path in asset-and-schedule.txt, respectively, and run
the invocation in args.sh with an unused output path. H3_R17_IDENTITY=off,
H3_COND_MANIFEST_HASH=off, H3_VAE_LOW_MEM=1, H3_LORA_STRENGTH=1 were set.
The CLI flag --dump-cond exits after capture even with -o, so exit 0 and
the condition file are correct; there is no MP4 or quality claim here.
A separate end-to-end native render without capture-only mode is R70.
