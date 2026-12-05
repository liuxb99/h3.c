#!/usr/bin/env python3
"""R18 evidence: Strata 8080 read-only probe (instruction #3: TTFT + tokens/s
measured *during* the video pass, not just health).

This build of Strata answers 404 on /v1/completions (that fact is recorded
as evidence) and serves /v1/chat/completions with a server-side `timings`
block.  The probe therefore records:

  ttft_proxy_s  <- server timings.prompt_ms (prefill; excludes queue wait)
  tok_per_s     <- server timings.predicted_per_second, cross-checked with
                   usage.completion_tokens / predicted_ms
  e2e_s         <- client-measured request round trip
  text          <- reasoning_content + content (reasoning tokens count
                   toward completion_tokens on this reasoning model)

One JSON line per invocation for appending to a timeline; never mutates
Strata state.  Mid-run invocations deliberately measure the interference
our video pass puts on Strata while the DiT is denoising.
"""
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8080"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "ad-hoc"
    out = {"tag": tag, "ts": time.strftime("%F %T")}
    try:
        with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
            status, body = r.status, r.read()
        out["models_status"] = status
        out["models_sha"] = hashlib.sha256(body).hexdigest()[:12]
        models = json.loads(body).get("data", [])
        out["models"] = [m.get("id") for m in models]
        out["models_count"] = len(models)
        model = out["models"][0] if models else None
    except Exception as exc:
        print(json.dumps({**out, "error": "models: %s" % exc}))
        return 1

    payload = {"model": model,
               "messages": [{"role": "user", "content": "ping"}],
               "max_tokens": 16}
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            out["status"] = resp.status
            data = json.loads(resp.read().decode("utf-8", "replace"))
        out["e2e_s"] = round(time.perf_counter() - t0, 3)
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        out["completion_tokens"] = usage.get("completion_tokens")
        out["reasoning_tokens"] = (
            usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        out["finish_reason"] = choice.get("finish_reason")
        out["text"] = text[:200]
        if timings:
            out["ttft_proxy_s"] = round(timings.get("prompt_ms", 0) / 1000.0, 3)
            out["prefill_tok_per_s"] = round(
                timings.get("prompt_per_second", 0), 2)
            out["decode_ms"] = round(timings.get("predicted_ms", 0), 1)
            out["tok_per_s"] = round(timings.get("predicted_per_second", 0), 2)
        n = out.get("completion_tokens")
        d = out.get("decode_ms")
        if n and d:
            out["tok_per_s_check"] = round(n / (d / 1000.0), 2)
        out["endpoint"] = ("/v1/chat/completions "
                           "(/v1/completions -> 404 on this build)")
    except urllib.error.HTTPError as exc:
        out["status"] = exc.code
        out["e2e_s"] = round(time.perf_counter() - t0, 3)
        out["error"] = "chat HTTP %s: %s" % (
            exc.code, exc.read()[:200].decode("utf-8", "replace"))
    except Exception as exc:
        out["error"] = "chat: %s" % exc
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out.get("status") == 200 else 1


sys.exit(main())
