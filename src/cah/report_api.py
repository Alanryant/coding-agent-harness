"""Markdown tables for the OpenRouter experiments (Freehand vs mini-swe-agent arms, per model).

python -m cah.report_api --root qwen=/runs/api_qwen --root opus=/runs/api_opus > API_RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cah.campaign import outcomes
from cah.data import subset_ids
from cah.stats import discordant, mcnemar_two_sided, noise_band, paired_bootstrap, rate

ARM_LABEL = {"base": "mini-swe-agent (patch.txt submit)", "submitfix": "mini-swe-agent + diff submit",
             "testfb": "mini-swe-agent + diff submit + test feedback", "freehand": "Freehand runtime (unmodified)"}


def arm_runs(root: Path) -> dict[str, list[str]]:
    runs = sorted(p.name for p in root.iterdir() if (p / "eval.json").exists())
    out: dict[str, list[str]] = {}
    for n in runs:
        out.setdefault(n.rpartition("_r")[0], []).append(n)
    return out


def mean_outcome(root: Path, names: list[str], ids: list[str]) -> dict[str, float]:
    ys = [outcomes(root, n, ids) for n in names]
    return {i: sum(y[i] for y in ys) / len(ys) for i in ids if all(i in y for y in ys)}


def report(label: str, root: Path, ids: list[str]) -> list[str]:
    s = json.loads((root / "api_summary.json").read_text())
    arms = arm_runs(root)
    order = [a for a in ("base", "submitfix", "testfb", "freehand") if a in arms]
    L = [f"### {label}", "",
         "| arm | resolved per run | mean | $ / instance | steps | input tok (k) | output tok (k) | empty patch |",
         "|---|---|---|---|---|---|---|---|"]
    for a in order:
        rs = [s["runs"][n] for n in arms[a]]
        per = " / ".join(f"{r['resolved']}/{r['n']}" for r in rs)
        m = sum(r["rate"] for r in rs) / len(rs)
        L.append(f"| {ARM_LABEL.get(a, a)} | {per} | {100 * m:.1f}% | {sum(r['cost_mean'] for r in rs) / len(rs):.3f} | "
                 f"{sum(r['steps_mean'] for r in rs) / len(rs):.1f} | {sum(r['tokens_in_mean'] for r in rs) / len(rs) / 1000:.0f} | "
                 f"{sum(r['tokens_out_mean'] for r in rs) / len(rs) / 1000:.1f} | {sum(r['empty_patch'] for r in rs)} |")
    ref = "submitfix" if "submitfix" in arms else order[0]
    L += ["", f"Paired against {ARM_LABEL.get(ref, ref)} (per-instance mean over runs; bootstrap over instances; "
          "exact McNemar on run-1 discordant pairs):", "",
          "| arm | Δ (pt) | 95% CI | wins / losses (run 1) | McNemar p |", "|---|---|---|---|---|"]
    y_ref = mean_outcome(root, arms[ref], ids)
    for a in order:
        if a == ref:
            continue
        y = mean_outcome(root, arms[a], ids)
        b = paired_bootstrap(y, y_ref, seed=label + a)
        w, l, _ = discordant(outcomes(root, arms[a][0], ids), outcomes(root, arms[ref][0], ids))
        lo, hi = b["ci95"]
        L.append(f"| {ARM_LABEL.get(a, a)} | {100 * b['delta']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {w} / {l} | "
                 f"{mcnemar_two_sided(w, l):.2f} |")
    for a in order:
        if len(arms[a]) >= 2:
            y1, y2 = outcomes(root, arms[a][0], ids), outcomes(root, arms[a][1], ids)
            flips = sum(y1[i] != y2[i] for i in y1 if i in y2)
            L.append("")
            L.append(f"Same-arm replicate ({ARM_LABEL.get(a, a)}): {flips}/{len(y1)} instances flip between runs; "
                     f"95% noise band for a single-run difference on {len(y1)} instances: "
                     f"±{100 * noise_band(y1, y2, len(y1)):.1f} pt.")
            break
    fh = [s["runs"][n] for n in arms.get("freehand", [])]
    if fh:
        L.append("")
        L.append(f"Freehand transcript edits per instance: {sum(r['transcript_edits_mean'] for r in fh) / len(fh):.2f}; "
                 f"exit statuses: {', '.join(json.dumps(r['exit_status']) for r in fh)}.")
    spent = sum(r["cost_total"] for r in s["runs"].values())
    L += ["", f"Model spend for these runs (OpenRouter usage): ${spent:.2f}.", ""]
    return L


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", action="append", required=True, help="label=path")
    p.add_argument("--subset", default="all")
    a = p.parse_args(argv)
    ids = subset_ids(a.subset)
    out = ["## Freehand vs mini-swe-agent on SWE-bench Verified (93 instances, OpenRouter)", ""]
    for spec in a.root:
        label, _, path = spec.partition("=")
        out += report(label, Path(path), ids)
    print("\n".join(out))


if __name__ == "__main__":
    main()
