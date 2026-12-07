"""Check the pre-fix actual audio/video init flat prefixes saved by R75."""
import hashlib
import math
import struct
import sys
from pathlib import Path


def run(taps):
    raw = [next(taps.glob(f"step0_denoise_input_{suffix}_*")).read_bytes()
           for suffix in ("latents", "audio")]
    video, audio = [struct.unpack(f"<{len(x)//4}f", x) for x in raw]
    n = min(len(video), len(audio))
    video, audio = video[:n], audio[:n]
    equal = sum(v == a for v, a in zip(video, audio))
    cosine = sum(v * a for v, a in zip(video, audio)) / math.sqrt(
        sum(v * v for v in video) * sum(a * a for a in audio))
    print(f"legacy init overlap={equal}/{n} cosine={cosine:.9g}")
    for kind, payload in zip(("video", "audio"), raw):
        print(f"{kind} f32 SHA256 {hashlib.sha256(payload).hexdigest()}")
    if not n or equal != n:
        raise SystemExit("Legacy capture does not reproduce the shared prefix")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
