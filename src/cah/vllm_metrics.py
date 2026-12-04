"""Scrape vLLM's Prometheus /metrics and diff counters between two snapshots."""

from __future__ import annotations

import re
import urllib.request

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")
WANTED = (
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:prompt_tokens",
    "vllm:generation_tokens",
    "vllm:request_success",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:num_preemptions",
)


def scrape(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        text = urllib.request.urlopen(url, timeout=10).read().decode()
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        name = m.group(1).removesuffix("_total")
        if name in WANTED:
            out[name] = out.get(name, 0.0) + float(m.group(3))
    return out


def diff(before: dict, after: dict) -> dict:
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in set(before) | set(after)}
    res = {"raw": d}
    q, h = d.get("vllm:prefix_cache_queries", 0.0), d.get("vllm:prefix_cache_hits", 0.0)
    if q > 0:
        res["prefix_cache_hit_rate"] = h / q
    for key, name in (("time_to_first_token_seconds", "ttft_mean_s"), ("inter_token_latency_seconds", "itl_mean_s"),
                      ("e2e_request_latency_seconds", "e2e_mean_s")):
        c = d.get(f"vllm:{key}_count", 0.0)
        if c > 0:
            res[name] = d.get(f"vllm:{key}_sum", 0.0) / c
    res["prompt_tokens"] = d.get("vllm:prompt_tokens", 0.0)
    res["generation_tokens"] = d.get("vllm:generation_tokens", 0.0)
    res["preemptions"] = d.get("vllm:num_preemptions", 0.0)
    return res
