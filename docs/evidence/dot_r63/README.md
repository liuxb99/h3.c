# R63: native packed Ref2VA 1344x768, timeout before MP4
The text-only R62 failure did not test ordered reference conditioning.
Here we reused the existing production prompt/reference cache from lead
af23425, but the base remained packed FL2VA IQ1_S, not the production
Ref2VA convrot checkpoint. No claim of equivalent checkpoints.

The engine replayed 1502 text tokens and 96,768 condition scalars, then
actually executed four out of six denoise steps plus part of step five.
Real adapters ran 817 times before the time guard terminated our child
at 1126 seconds. There is no MP4 and no visual pass. 9,640 tokens per
core layer, 3.64 GiB resident packed weights, observed peak sampled RSS
17,675,312 KiB (not process peak physical footprint). Mac free-memory
reported 93% at stop, Strata 8080 health byte-identical, swap used fell
32 MiB. The reason for stopping was elapsed time, not memory or HTTP.

R64 keeps that exact cached reference canvas but narrows the render.
See reproduce.sh. Never launch a second H3 alongside the guarded trial.
