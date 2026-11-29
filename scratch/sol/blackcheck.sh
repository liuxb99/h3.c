#!/bin/bash
# blackcheck.sh MP4 [MP4...] — per-file frame count, near-black frames (YAVG<16), black pixels (MIN<=1), mean luma, NaN check proxy (YAVG NaN).
set -u
for f in "$@"; do
  echo "== $f"
  ffmpeg -hide_banner -i "$f" -vf "signalstats,metadata=print:file=-" -f null - 2>/dev/null |
  awk '/lavfi.signalstats.YAVG=/ {v=$0; sub(/.*=/,"",v); n++; s+=v; if(v+0<=16)b++; if(v=="nan"||v=="NAN")nan++}
       /lavfi.signalstats.YMIN=/ {v=$0; sub(/.*=/,"",v); if(v+0<=1) darkpix++; mn=v}
       /lavfi.signalstats.YMAX=/ {v=$0; sub(/.*=/,"",v); if(mn!="" && mn==v) flat++; mn=""}
       END {if(!n){print "NO_FRAMES"; exit} printf "frames=%d black_frames(YAVG<=16)=%d (%.1f%%) flat_constant_frames=%d nan_frames=%d frames_with_min<=1=%d mean_yavg=%.1f\n", n, b, 100.0*b/n, flat+0, nan+0, darkpix+0, s/n}'
done
