"""Render one instance's trace as a self-contained HTML replay page.

python -m cah.replay RUN_DIR INSTANCE_ID > replay.html
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

from cah.trace import read_trace

CSS = """body{font:14px/1.45 -apple-system,Segoe UI,sans-serif;max-width:1100px;margin:24px auto;color:#1d1d1f}
h1{font-size:20px}.meta{color:#555;margin-bottom:16px}.ev{border-left:3px solid #ccc;padding:6px 12px;margin:8px 0}
.model{border-color:#4a6fa5}.exec{border-color:#6a9955}.lint{border-color:#c9711a}.todo{border-color:#8a63d2}
.err{border-color:#c0392b}.tag{font-size:12px;color:#666}pre{white-space:pre-wrap;background:#f6f6f6;padding:8px;
margin:4px 0;font:12px/1.4 ui-monospace,Menlo,monospace;max-height:320px;overflow:auto}"""


def render(run_dir: Path, iid: str) -> str:
    tr = read_trace(run_dir / "instances" / iid / "trace.jsonl")
    ev = json.loads((run_dir / "eval.json").read_text()).get(iid, {}) if (run_dir / "eval.json").exists() else {}
    t0 = tr[0]["t"] if tr else 0
    rows = []
    for e in tr:
        typ = e.get("type")
        ts = f"+{e['t'] - t0:7.1f}s"
        esc = lambda s: html.escape(str(s or ""))
        if typ == "model":
            rows.append(f'<div class="ev model"><div class="tag">{ts} step {e["step"]} · model {e["latency_s"]:.2f}s · '
                        f'{e["prompt_tokens"]} in / {e["completion_tokens"]} out'
                        f'{" · masked " + str(e["masked_obs"]) if e.get("masked_obs") else ""}</div><pre>{esc(e.get("thought"))}</pre></div>')
        elif typ == "exec":
            cls = "exec" if e.get("returncode") in (0, None) else "exec err"
            rows.append(f'<div class="ev {cls}"><div class="tag">{ts} step {e["step"]} · rc={e.get("returncode")} · '
                        f'{e.get("dur_s", 0):.2f}s · {e.get("out_chars", 0)} chars</div><pre>$ {esc(e.get("command"))}</pre>'
                        f'<pre>{esc(e.get("out_head"))}</pre></div>')
        elif typ == "lint" and not e.get("new_errors"):
            continue  # clean lint passes are only counted, not shown
        elif typ == "submit_check":
            rows.append(f'<div class="ev err"><div class="tag">{ts} step {e["step"]} · submission rejected</div><pre>{esc(e.get("reason"))}</pre></div>')
        elif typ in ("lint", "todo"):
            body = e.get("todo") if typ == "todo" else f'{e.get("new_errors")} new error(s) in {", ".join(e.get("files", []))}'
            rows.append(f'<div class="ev {typ}"><div class="tag">{ts} step {e["step"]} · {typ}</div><pre>{esc(body)}</pre></div>')
        elif typ in ("end", "env_error", "format_error"):
            rows.append(f'<div class="ev err"><div class="tag">{ts} {typ}</div><pre>{esc(json.dumps(e))}</pre></div>')
    head = (f"<h1>{html.escape(iid)}</h1><div class='meta'>run {html.escape(run_dir.name)} · "
            f"outcome <b>{html.escape(str(ev.get('failure', '?')))}</b> · steps {ev.get('n_steps')} · wall {ev.get('wall_s')}s</div>")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(iid)}</title><style>{CSS}</style></head><body>{head}{''.join(rows)}</body></html>"


if __name__ == "__main__":
    print(render(Path(sys.argv[1]), sys.argv[2]))
