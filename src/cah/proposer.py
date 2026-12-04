"""Proposer: reads the incumbent's failures and proposes small structured edits to HarnessSpec."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cah.harness import EDITABLE_FIELDS, EditError, HarnessSpec, apply_edits
from cah.stable import stable_hash
from cah.trace import read_trace

SYSTEM = """You improve the harness of an autonomous coding agent that fixes GitHub issues (SWE-bench) with a bash tool inside a Docker sandbox.
You cannot change the model. You can only edit the harness specification, a small JSON object:
- guidelines: list of short workflow instructions appended to the agent's task prompt (max 8, each <= 320 chars)
- lessons: list of short experience notes learned from earlier tasks (max 8, each <= 320 chars)
- obs_max_chars (int 2000..20000): command outputs longer than this are cut to head + tail
- lint_feedback (bool): after each step, pyflakes runs on modified files and new errors are reported to the agent
- todo (bool) and todo_every (int 3..30): the agent keeps /tmp/todo.md; it is re-shown every todo_every steps
- compaction (bool), compaction_keep_last (int 3..20), compaction_trigger_tokens (int 12000..56000): old observations are elided once the prompt exceeds the trigger
Edit operations (JSON): {"op": "add_guideline", "text": ...}, {"op": "replace_guideline", "index": i, "text": ...}, {"op": "remove_guideline", "index": i}, {"op": "add_lesson", "text": ...}, {"op": "remove_lesson", "index": i}, {"op": "set", "field": ..., "value": ...}.
Propose ONE small, targeted change (1 to 3 operations) that you expect to raise the fraction of issues the agent resolves, based on the failure evidence. Generic advice the agent already follows will not help; target a failure pattern you can see in the evidence.
Answer with a single JSON object and nothing else: {"rationale": "<= 3 sentences", "edits": [ ... ]}"""

LESSON_ONLY = """\nThis time you may ONLY use add_lesson / remove_lesson operations: write 1 or 2 concrete lessons distilled from the trajectories (what the agent should do differently on similar issues)."""


def _short(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 20] + " ...[truncated]"


def failure_digest(run_dir: Path, eval_json: dict, instances: dict, k: int = 6, seed: str = "",
                   pick: list[str] | None = None) -> str:
    """Summarise the run: failure-class counts plus k sampled failing trajectories."""
    counts: dict[str, int] = {}
    for v in eval_json.values():
        counts[v["failure"]] = counts.get(v["failure"], 0) + 1
    n = len(eval_json)
    steps = [v.get("n_steps") or 0 for v in eval_json.values()]
    lines = [f"Incumbent results on {n} issues: " + ", ".join(f"{c}={m}" for c, m in sorted(counts.items(), key=lambda x: -x[1])),
             f"Mean steps per issue: {sum(steps) / max(n, 1):.1f} (limit 100).", ""]
    failing = pick if pick is not None else sorted(
        [i for i, v in eval_json.items() if not v["resolved"]], key=lambda i: stable_hash("digest", seed, i))[:k]
    for iid in failing:
        v = eval_json[iid]
        tr = read_trace(run_dir / "instances" / iid / "trace.jsonl")
        thoughts = [e.get("thought", "") for e in tr if e.get("type") == "model"]
        cmds = [e for e in tr if e.get("type") == "exec"]
        lines.append(f"### {iid}  failure={v['failure']}  steps={v.get('n_steps')}")
        lines.append("Issue (start): " + _short(instances.get(iid, {}).get("problem_statement", ""), 500))
        for t in thoughts[-3:]:
            lines.append("Agent thought: " + _short(t, 300))
        for e in cmds[-3:]:
            lines.append(f"Command (rc={e.get('returncode')}): " + _short(e.get("command", ""), 200))
        lines.append("")
    return "\n".join(lines)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in proposer output")
    return json.loads(m.group(0))


def propose(spec: HarnessSpec, digest: str, *, lesson_only: bool, model_kwargs: dict, model_name: str,
            name: str, seed: int, max_tries: int = 4) -> tuple[HarnessSpec | None, dict]:
    import litellm

    system = SYSTEM + (LESSON_ONLY if lesson_only else "")
    user = f"Current harness specification:\n{spec.model_dump_json(indent=1, exclude={'name'})}\n\nFailure evidence:\n{digest}"
    log = {"attempts": []}
    kw = {k: v for k, v in model_kwargs.items() if k not in ("max_tokens",)}
    for t in range(max_tries):
        resp = litellm.completion(model=model_name, messages=[{"role": "system", "content": system},
                                                              {"role": "user", "content": user}],
                                  max_tokens=1024, seed=seed * 10 + t, **kw)
        text = resp.choices[0].message.content or ""
        try:
            obj = extract_json(text)
            edits = obj.get("edits", [])
            if not 1 <= len(edits) <= 3:
                raise EditError("need 1..3 edits")
            if lesson_only and any(e.get("op") not in ("add_lesson", "remove_lesson") for e in edits):
                raise EditError("lesson-only candidate used other ops")
            cand = apply_edits(spec, edits, name=name)
            log["attempts"].append({"ok": True, "text": text})
            log |= {"rationale": obj.get("rationale", ""), "edits": edits}
            return cand, log
        except Exception as e:  # invalid proposal -> resample
            log["attempts"].append({"ok": False, "error": f"{type(e).__name__}: {e}", "text": text[:2000]})
    return None, log


__all__ = ["propose", "failure_digest", "EDITABLE_FIELDS"]
