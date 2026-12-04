"""Aggregate metrics per run: resolve rate, failure taxonomy, steps, tokens, latency percentiles.

python -m cah.report RUN_DIR [RUN_DIR ...] > table.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cah.evaluate import FAILURE_CLASSES
from cah.stats import quantile
from cah.trace import read_trace


def run_metrics(run_dir: Path) -> dict:
    from cah.data import load_split

    keep = set(load_split()["all"])
    ev = {i: v for i, v in json.loads((run_dir / "eval.json").read_text()).items() if i in keep}
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    lat, exec_dur, tok_in, tok_out, steps, wall = [], [], [], [], [], []
    lint_hits = todo_n = masked = 0
    for iid, v in ev.items():
        tr = read_trace(run_dir / "instances" / iid / "trace.jsonl")
        lat += [e["latency_s"] for e in tr if e.get("type") == "model"]
        exec_dur += [e["dur_s"] for e in tr if e.get("type") == "exec" and "dur_s" in e]
        st = v.get("stats") or {}
        tok_in.append(st.get("tokens_in", 0))
        tok_out.append(st.get("tokens_out", 0))
        lint_hits += 1 if st.get("lint_reports") else 0
        todo_n += 1 if st.get("todo_reminders") else 0
        masked += 1 if st.get("masked_obs") else 0
        steps.append(v.get("n_steps") or 0)
        wall.append(v.get("wall_s") or 0)
    n = len(ev)
    fails = {c: sum(1 for v in ev.values() if v["failure"] == c) for c in FAILURE_CLASSES}
    return {
        "run": run_dir.name, "n": n, "resolved": sum(v["resolved"] for v in ev.values()),
        "resolve_rate": sum(v["resolved"] for v in ev.values()) / max(n, 1),
        "failures": {k: v for k, v in fails.items() if v},
        "steps_mean": sum(steps) / max(n, 1), "steps_p50": quantile(steps, .5),
        "tokens_in_mean": sum(tok_in) / max(n, 1), "tokens_out_mean": sum(tok_out) / max(n, 1),
        "model_latency_p50_s": quantile(lat, .5), "model_latency_p95_s": quantile(lat, .95),
        "exec_p50_s": quantile(exec_dur, .5), "exec_p95_s": quantile(exec_dur, .95),
        "instance_wall_p50_s": quantile(wall, .5), "instance_wall_p95_s": quantile(wall, .95),
        "run_wall_s": meta.get("wall_s"), "vllm": {k: v for k, v in (meta.get("vllm") or {}).items() if k != "raw"},
        "instances_with_lint_feedback": lint_hits, "instances_with_todo": todo_n, "instances_with_masking": masked,
    }


def markdown(rows: list[dict]) -> str:
    head = "| run | resolved | steps (mean) | tokens in/out (mean) | model p50/p95 s | prefix-cache hit | wall p50 s | top failures |"
    out = [head, "|" + "---|" * 8]
    for r in rows:
        top = ", ".join(f"{k} {v}" for k, v in sorted(r["failures"].items(), key=lambda x: -x[1]) if k != "resolved")
        hit = r["vllm"].get("prefix_cache_hit_rate")
        out.append(f"| {r['run']} | {r['resolved']}/{r['n']} ({r['resolve_rate']:.1%}) | {r['steps_mean']:.1f} | "
                   f"{r['tokens_in_mean'] / 1e3:.0f}k / {r['tokens_out_mean'] / 1e3:.1f}k | "
                   f"{r['model_latency_p50_s']:.2f} / {r['model_latency_p95_s']:.2f} | "
                   f"{'' if hit is None else f'{hit:.1%}'} | {r['instance_wall_p50_s']:.0f} | {top} |")
    return "\n".join(out)


if __name__ == "__main__":
    rows = [run_metrics(Path(p)) for p in sys.argv[1:] if (Path(p) / "eval.json").exists()]
    print(markdown(rows))
    print("\n```json\n" + json.dumps(rows, indent=1) + "\n```")
