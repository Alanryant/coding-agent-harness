"""Append-only JSONL trace writer (one file per instance)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class TraceWriter:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def write(self, event: dict) -> None:
        if not self.path:
            return
        event = {"t": round(time.time(), 3), **event}
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")


def read_trace(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
