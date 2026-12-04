"""HarnessAgent: mini-swe-agent's DefaultAgent plus tracing and three harness features.

Features (each switched by HarnessSpec):
  * lint feedback   after a step, pyflakes runs on modified tracked .py files; only errors that
                    are new relative to HEAD are shown (undefined names, syntax errors, ...)
  * todo            the agent keeps /tmp/todo.md; its current content is re-shown every N steps
  * compaction      observation masking: once the prompt grows past a budget, observations older
                    than the last K turns are cut to a short head (the full log stays in the trace)
"""

from __future__ import annotations

import base64
import hashlib
import re
import time

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import FormatError, InterruptAgentFlow, LimitsExceeded, Submitted, TimeExceeded

from cah.harness import HarnessSpec
from cah.regress import RegressionChecker, collect_patch, rejection_text, test_hint
from cah.trace import TraceWriter

LINT_KEEP = (
    "undefined name",
    "invalid syntax",
    "unexpected indent",
    "unindent does not match",
    "expected an indented block",
    "syntaxerror",
    "redefinition of unused",
    "unexpected eof",
    "unterminated",
    "duplicate argument",
    "outside function",
    "unmatched",
    "was never closed",
    "indentationerror",
)
_LOC = re.compile(r"^[^:\n]+:\d+(?::\d+)?:?\s*")

LINT_SCRIPT = r"""
if ! python -c 'import pyflakes' 2>/dev/null; then python -m pip install -q pyflakes >/dev/null 2>&1; fi
if python -c 'import pyflakes' 2>/dev/null; then LINT="python -m pyflakes"; else LINT=""; fi
for f in $(git diff --name-only -- '*.py' 2>/dev/null | head -5); do
  [ -f "$f" ] || continue
  h=$(git diff -- "$f" | md5sum | cut -c1-8)
  echo "@@FILE $f $h"
  if [ -n "$LINT" ]; then $LINT "$f" 2>&1 | head -60; else python -m py_compile "$f" 2>&1 | head -20; fi
  echo "@@BASE"
  if [ -n "$LINT" ]; then git show HEAD:"$f" 2>/dev/null | $LINT - 2>&1 | head -80; fi
done
"""


def _norm(line: str) -> str:
    return _LOC.sub("", line.strip()).lower()


def parse_lint_output(text: str) -> dict[str, dict]:
    """Return {file: {"hash": h, "new": [lines]}} with only errors absent from the HEAD version."""
    out: dict[str, dict] = {}
    cur = None
    section = None
    for raw in text.splitlines():
        if raw.startswith("@@FILE "):
            _, f, h = raw.split(" ", 2)
            cur = {"hash": h.strip(), "cur": [], "base": []}
            out[f] = cur
            section = "cur"
            continue
        if raw.startswith("@@BASE"):
            section = "base"
            continue
        if cur is not None and raw.strip():
            cur[section].append(raw.rstrip())
    result = {}
    for f, d in out.items():
        base = [_norm(x) for x in d["base"]]
        new = []
        for line in d["cur"]:
            key = _norm(line)
            if key in base:
                base.remove(key)
                continue
            if any(k in line.lower() for k in LINT_KEEP):
                new.append(line)
        result[f] = {"hash": d["hash"], "new": new}
    return result


def compact_view(messages: list[dict], keep_last: int, head_chars: int = 200) -> tuple[list[dict], int]:
    """Observation masking. Returns (view, n_masked). The first two messages are never touched."""
    asst = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(asst) <= keep_last:
        return messages, 0
    cutoff = asst[-keep_last]
    view, n = [], 0
    for i, m in enumerate(messages):
        content = m.get("content")
        if 2 <= i < cutoff and m.get("role") in ("tool", "user") and isinstance(content, str) and len(content) > head_chars + 80:
            m = dict(m)
            m["content"] = (
                content[:head_chars]
                + f"\n[... {len(content) - head_chars} characters of this old observation were elided to save context; re-run the command if you need it ...]"
            )
            n += 1
        view.append(m)
    return view, n


def _chars(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            total += sum(len(str(x)) for x in c)
        for tc in m.get("tool_calls") or []:
            total += len(str(tc))
    return total


class HarnessAgent(DefaultAgent):
    def __init__(self, model, env, *, harness: HarnessSpec | None = None, trace: TraceWriter | None = None,
                 instance_meta: dict | None = None, **kwargs):
        super().__init__(model, env, config_class=AgentConfig, **kwargs)
        self.harness = harness or HarnessSpec()
        self.trace = trace or TraceWriter(None)
        self.meta = instance_meta or {}
        self.extra_template_vars |= {
            "harness_extra": self.harness.render_extra(),
            "obs_max_chars": self.harness.obs_max_chars,
            "patch_from_repo": self.harness.patch_from_repo,
            "test_hint": test_hint(self.meta["repo"], self.meta["test_cmd"])
            if self.harness.test_hint and self.meta.get("test_cmd") else "",
        }
        self.checker = (RegressionChecker(self.meta["repo"], self.meta["test_cmd"], self.meta["parse"])
                        if self.harness.regression_check and self.meta.get("test_cmd") else None)
        self._n_reg_rejections = 0
        self._n_empty_rejections = 0
        self._lint_reported: set[tuple[str, str]] = set()
        self._n_rejections = 0
        self.stats = {"tokens_in": 0, "tokens_out": 0, "tokens_cached": 0, "cost": 0.0, "lint_reports": 0,
                      "todo_reminders": 0, "masked_obs": 0, "format_errors": 0}

    # ------------------------------------------------------------------ model call
    def query(self) -> dict:
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded({"role": "exit", "content": "LimitsExceeded", "extra": {"exit_status": "LimitsExceeded", "submission": self._autosubmit()}})
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded({"role": "exit", "content": "TimeExceeded", "extra": {"exit_status": "TimeExceeded", "submission": self._autosubmit()}})
        self.n_calls += 1
        view, n_masked = self.messages, 0
        est_tokens = _chars(self.messages) / 3.2
        if self.harness.compaction and est_tokens > self.harness.compaction_trigger_tokens:
            view, n_masked = compact_view(self.messages, self.harness.compaction_keep_last)
        t0 = time.time()
        try:
            message = self.model.query(view)
        except FormatError:
            self.stats["format_errors"] += 1
            self.trace.write({"type": "format_error", "step": self.n_calls, "latency_s": round(time.time() - t0, 3)})
            raise
        latency = time.time() - t0
        self.cost += message.get("extra", {}).get("cost", 0.0)
        usage = (message.get("extra", {}).get("response") or {}).get("usage") or {}
        pt, ct = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        self.stats["tokens_in"] += pt
        self.stats["tokens_out"] += ct
        self.stats["tokens_cached"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        self.stats["cost"] = round(self.cost, 6)
        self.stats["masked_obs"] = max(self.stats["masked_obs"], n_masked)
        self.add_messages(message)
        self.trace.write(
            {
                "type": "model",
                "step": self.n_calls,
                "latency_s": round(latency, 3),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "est_full_tokens": int(est_tokens),
                "masked_obs": n_masked,
                "n_actions": len(message.get("extra", {}).get("actions", [])),
                "thought": (message.get("content") or "")[:600],
            }
        )
        return message

    # ------------------------------------------------------------------ actions
    def execute_actions(self, message: dict) -> list[dict]:
        outputs = []
        for action in message.get("extra", {}).get("actions", []):
            t0 = time.time()
            cmd = action.get("command", "")
            try:
                out = self.env.execute(action)
                if self.harness.patch_from_repo and (out.get("output") or "").lstrip().startswith("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"):
                    # e.g. `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt` with no patch.txt: rc != 0 upstream
                    raise Submitted({"role": "exit", "content": out.get("output", ""), "extra": {"exit_status": "Submitted", "submission": ""}})
            except Submitted as sub:
                self.trace.write({"type": "exec", "step": self.n_calls, "command": cmd[:2000], "submitted": True, "dur_s": round(time.time() - t0, 3)})
                rejection = self._on_submit(sub)
                if rejection is None:
                    raise sub
                outputs.append(rejection)
                continue
            except InterruptAgentFlow:
                self.trace.write({"type": "exec", "step": self.n_calls, "command": cmd[:2000], "submitted": True, "dur_s": round(time.time() - t0, 3)})
                raise
            outputs.append(out)
            text = out.get("output", "") or ""
            self.trace.write(
                {
                    "type": "exec",
                    "step": self.n_calls,
                    "command": cmd[:2000],
                    "returncode": out.get("returncode"),
                    "dur_s": round(time.time() - t0, 3),
                    "out_chars": len(text),
                    "out_head": text[:400],
                    "exception": out.get("exception_info", ""),
                }
            )
        msgs = self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))
        extra = []
        if self.harness.lint_feedback:
            extra += self._lint_messages()
        if self.harness.todo and self.n_calls % max(1, self.harness.todo_every) == 0:
            extra += self._todo_messages()
        if extra:
            msgs = msgs + self.add_messages(*extra)
        return msgs

    def _exec_text(self, command: str, timeout: int = 120) -> str:
        return self.env.execute({"command": command}, timeout=timeout).get("output") or ""

    def _autosubmit(self) -> str:
        """At a step/time limit, submit whatever is in the working tree (patch_from_repo only)."""
        if not self.harness.patch_from_repo:
            return ""
        try:
            patch = collect_patch(self._exec_text)
        except Exception as e:  # noqa: BLE001 - never lose the exit because of the collector
            self.trace.write({"type": "autosubmit", "error": repr(e)[:300]})
            return ""
        self.trace.write({"type": "autosubmit", "patch_chars": len(patch)})
        return patch

    def _on_submit(self, sub: Submitted) -> dict | None:
        """Decide what happens when the agent submits. Returns a rejection observation, or None to accept."""
        extra = sub.messages[0].setdefault("extra", {})
        if self.harness.patch_from_repo:
            try:
                extra["submission"] = collect_patch(self._exec_text)
            except Exception as e:  # noqa: BLE001
                self.trace.write({"type": "collect_error", "error": repr(e)[:300]})
            self.trace.write({"type": "collect", "step": self.n_calls, "patch_chars": len(extra.get("submission") or "")})
            if not (extra.get("submission") or "").strip() and self._n_empty_rejections < 1:
                self._n_empty_rejections += 1
                return {"output": "<submission_rejected>\nNo changes to non-test source files were found in /testbed "
                                  "(`git diff` is empty). Make your changes to the source files, then submit again with "
                                  "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.\n</submission_rejected>",
                        "returncode": 1, "exception_info": ""}
        if self.harness.submit_check:
            rej = self._check_submission(sub)
            if rej is not None:
                return rej
        if self.checker is not None and self._n_reg_rejections < 2 and (extra.get("submission") or "").strip():
            try:
                r = self.checker.check(self._exec_text, extra["submission"])
            except Exception as e:  # noqa: BLE001 - an infrastructure problem must not cost the submission
                r = {"status": "error", "error": repr(e)[:300]}
            self.trace.write({"type": "regression_check", "step": self.n_calls, **{k: v for k, v in r.items() if k != "excerpt"}})
            self.stats["regression_checks"] = self.stats.get("regression_checks", 0) + 1
            if r["status"] in ("regression", "crash"):
                self._n_reg_rejections += 1
                self.stats["regression_rejections"] = self._n_reg_rejections
                return {"output": rejection_text(r), "returncode": 1, "exception_info": ""}
        return None

    def _check_submission(self, sub: Submitted) -> dict | None:
        """Return a rejection observation if the submitted patch would not apply, else None (accept)."""
        if self._n_rejections >= 2:
            return None
        patch = (sub.messages[0].get("extra", {}) or {}).get("submission", "") or ""
        reason = ""
        if not patch.strip():
            reason = "The submission is empty."
        elif "diff --git" not in patch[:2000] and not patch.lstrip().startswith("--- "):
            reason = "The submission is not a unified diff produced by git."
        else:
            b64 = base64.b64encode(patch.encode()).decode()
            if len(b64) > 100_000:
                return None  # too large to pass through `docker exec`; accept unchecked
            try:
                out = self.env.execute({"command": f"echo {b64} | base64 -d > /tmp/cah_sub.diff && git apply --check --cached /tmp/cah_sub.diff 2>&1 | head -20"}, timeout=60)
            except InterruptAgentFlow:
                return None
            text = (out.get("output") or "").strip()
            if out.get("returncode") == 0 and not text:
                return None
            reason = "`git apply --check` against the original repository failed:\n" + text[:1500]
        self._n_rejections += 1
        self.stats["submit_rejections"] = self._n_rejections
        self.trace.write({"type": "submit_check", "step": self.n_calls, "rejected": True, "reason": reason[:500]})
        return {
            "output": (
                "<submission_rejected>\n" + reason + "\nYour patch was NOT submitted. Do not write patch files by hand. "
                "Regenerate it from your working-tree changes with `git diff -- <the source files you changed> > patch.txt`, "
                "inspect it, then submit again with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt`.\n</submission_rejected>"
            ),
            "returncode": 1,
            "exception_info": "",
        }

    def _lint_messages(self) -> list[dict]:
        t0 = time.time()
        try:
            out = self.env.execute({"command": LINT_SCRIPT}, timeout=120)
        except InterruptAgentFlow:
            return []
        parsed = parse_lint_output(out.get("output", "") or "")
        lines = []
        for f, d in parsed.items():
            key = (f, d["hash"])
            if not d["new"] or key in self._lint_reported:
                continue
            self._lint_reported.add(key)
            lines.extend(d["new"][:6])
        self.trace.write({"type": "lint", "step": self.n_calls, "files": list(parsed), "new_errors": len(lines), "dur_s": round(time.time() - t0, 3)})
        if not lines:
            return []
        self.stats["lint_reports"] += 1
        body = "\n".join(lines[:12])
        return [
            {
                "role": "user",
                "content": (
                    "<lint_feedback>\nA static check (pyflakes) of the source files you modified found problems "
                    f"that are not in the original version of those files:\n{body}\n"
                    "Fix them before you submit.\n</lint_feedback>"
                ),
                "extra": {"harness": "lint"},
            }
        ]

    def _todo_messages(self) -> list[dict]:
        try:
            out = self.env.execute({"command": "cat /tmp/todo.md 2>/dev/null | head -40"}, timeout=30)
        except InterruptAgentFlow:
            return []
        todo = (out.get("output") or "").strip()
        self.stats["todo_reminders"] += 1
        self.trace.write({"type": "todo", "step": self.n_calls, "todo": todo[:1500]})
        if todo:
            content = f"<todo_reminder>\nYour current plan (/tmp/todo.md):\n{todo}\nUpdate it if it is out of date, then continue.\n</todo_reminder>"
        else:
            content = "<todo_reminder>\nYou have not written /tmp/todo.md yet. Write a short checklist plan for the remaining work now.\n</todo_reminder>"
        return [{"role": "user", "content": content, "extra": {"harness": "todo"}}]

    # ------------------------------------------------------------------ serialisation
    def serialize(self, *extra_dicts) -> dict:
        data = super().serialize(*extra_dicts)
        data["info"]["harness"] = {"name": self.harness.name, "digest": self.harness.digest(), "spec": self.harness.model_dump()}
        data["info"]["harness_stats"] = self.stats
        return data


def text_hash(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:8]
