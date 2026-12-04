"""HarnessSpec: the editable surface of the agent harness.

Everything the self-improvement loop may change lives here, so every candidate is
a small, attributable, serialisable diff against the incumbent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

MAX_GUIDELINES = 8
MAX_LESSONS = 8
MAX_TEXT = 320

TODO_INSTRUCTION = (
    "Keep a short plan in /tmp/todo.md as a markdown checklist (- [ ] item / - [x] item). "
    "Write it after you have read the relevant code, and update it whenever you finish or change a step."
)


class HarnessSpec(BaseModel):
    name: str = "base"
    guidelines: list[str] = Field(default_factory=list)
    """Extra workflow guidance appended to the task prompt."""
    lessons: list[str] = Field(default_factory=list)
    """Experience-memory entries. They only enter through the acceptance gate."""
    obs_max_chars: int = 10000
    """Observations longer than this are cut to head + tail."""
    lint_feedback: bool = False
    """After each step, run pyflakes on modified .py files and report new errors."""
    todo: bool = False
    """Ask the agent to keep /tmp/todo.md and re-show it every `todo_every` steps."""
    todo_every: int = 10
    submit_check: bool = False
    """Before accepting a submission, check it with `git apply --check`; reject (at most twice) if it does not apply."""
    patch_from_repo: bool = False
    """Submission = `git diff HEAD` of the working tree (tests and stray scripts excluded), not agent-written text;
    the working tree is also submitted automatically when the step or time limit is reached."""
    test_hint: bool = False
    """Tell the agent the repository's own test command."""
    regression_check: bool = False
    """On submit, run existing tests related to the changed code; reject (at most twice) if tests that pass on the
    original code fail with the change."""
    compaction: bool = False
    """Observation masking: once the prompt exceeds `compaction_trigger_tokens`, old observations are elided."""
    compaction_keep_last: int = 8
    compaction_trigger_tokens: int = 40000

    def digest(self) -> str:
        payload = self.model_dump(exclude={"name"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def render_extra(self) -> str:
        parts = []
        if self.todo:
            parts.append(TODO_INSTRUCTION)
        parts.extend(self.guidelines)
        if self.lessons:
            parts.append("Lessons from earlier tasks:\n" + "\n".join(f"- {x}" for x in self.lessons))
        return "\n\n".join(parts)

    @classmethod
    def load(cls, path: str | Path) -> "HarnessSpec":
        return cls.model_validate_json(Path(path).read_text())

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.model_dump_json(indent=2))


# ---------------------------------------------------------------- edit operations
EDITABLE_FIELDS = {
    "obs_max_chars": (int, 2000, 20000),
    "lint_feedback": (bool, None, None),
    "submit_check": (bool, None, None),
    "patch_from_repo": (bool, None, None),
    "test_hint": (bool, None, None),
    "regression_check": (bool, None, None),
    "todo": (bool, None, None),
    "todo_every": (int, 3, 30),
    "compaction": (bool, None, None),
    "compaction_keep_last": (int, 3, 20),
    "compaction_trigger_tokens": (int, 12000, 56000),
}


class EditError(ValueError):
    pass


def apply_edits(spec: HarnessSpec, edits: list[dict], name: str = "") -> HarnessSpec:
    """Apply a list of edit ops and return a new spec. Raises EditError on invalid ops.

    Ops: add_guideline{text}, remove_guideline{index}, replace_guideline{index,text},
         add_lesson{text}, remove_lesson{index}, set{field,value}.
    """
    new = spec.model_copy(deep=True)
    for e in edits:
        op = e.get("op")
        if op in ("add_guideline", "add_lesson", "replace_guideline"):
            text = str(e.get("text", "")).strip()
            if not text or len(text) > MAX_TEXT:
                raise EditError(f"{op}: text must be 1..{MAX_TEXT} chars")
        if op == "add_guideline":
            if len(new.guidelines) >= MAX_GUIDELINES:
                raise EditError("too many guidelines")
            new.guidelines.append(text)
        elif op == "replace_guideline":
            i = _index(e, new.guidelines)
            new.guidelines[i] = text
        elif op == "remove_guideline":
            new.guidelines.pop(_index(e, new.guidelines))
        elif op == "add_lesson":
            if len(new.lessons) >= MAX_LESSONS:
                raise EditError("too many lessons")
            new.lessons.append(text)
        elif op == "remove_lesson":
            new.lessons.pop(_index(e, new.lessons))
        elif op == "set":
            field = e.get("field")
            if field not in EDITABLE_FIELDS:
                raise EditError(f"field {field!r} is not editable")
            typ, lo, hi = EDITABLE_FIELDS[field]
            value = e.get("value")
            if typ is bool:
                if not isinstance(value, bool):
                    raise EditError(f"{field} must be a bool")
            else:
                try:
                    value = int(value)
                except (TypeError, ValueError) as exc:
                    raise EditError(f"{field} must be an int") from exc
                if not lo <= value <= hi:
                    raise EditError(f"{field} must be in [{lo}, {hi}]")
            setattr(new, field, value)
        else:
            raise EditError(f"unknown op {op!r}")
    if name:
        new.name = name
    if new.digest() == spec.digest():
        raise EditError("edit is a no-op")
    return new


def _index(e: dict, seq: list) -> int:
    try:
        i = int(e.get("index"))
    except (TypeError, ValueError) as exc:
        raise EditError("index must be an int") from exc
    if not 0 <= i < len(seq):
        raise EditError(f"index {i} out of range")
    return i
