"""Write RESULTS.md from the ablation, RSI and critic outputs.

python -m cah.summarize --ablation RUNS/ablate --rsi RUNS/rsi --critic RUNS/critic > RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cah.harness import HarnessSpec
from cah.report import markdown, run_metrics


def pct(x):
    return "—" if x is None else f"{100 * x:+.1f}"


def ablation_section(root: Path) -> list[str]:
    out = ["## 1. Harness ablations (93 SWE-bench Verified instances, official harness)", ""]
    names = [n for n in ("base_r1", "base_r2", "lint", "todo", "compact", "all", "check") if (root / n / "eval.json").exists()]
    out.append(markdown([run_metrics(root / n) for n in names]))
    s = json.loads((root / "ablation_summary.json").read_text()) if (root / "ablation_summary.json").exists() else {}
    if s.get("vs_base_r1"):
        out += ["", "Paired difference vs. base_r1 (same 93 instances; stratified bootstrap 95% CI; exact McNemar):", "",
                "| config | resolve rate | Δ (pt) | 95% CI | wins / losses | McNemar p |", "|---|---|---|---|---|---|"]
        for n, d in s["vs_base_r1"].items():
            out.append(f"| {n} | {s['rates'][n]:.1%} | {100 * d['delta']:+.1f} | [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] | "
                       f"{d['wins']} / {d['losses']} | {d['p_mcnemar_two_sided']:.2f} |")
    if "noise_band_half" in s:
        out += ["", f"Run-to-run noise of the SAME harness: {s['replicate_flip_rate']:.0%} of instances flip between base_r1 and "
                f"base_r2; 95% noise band of |Δ| = {100 * s['noise_band_half']:.1f} pt on a half ({s['split']['A']} instances), "
                f"{100 * s['noise_band_full']:.1f} pt on the full set."]
    return out


def rsi_section(root: Path) -> list[str]:
    st = json.loads((root / "rsi_state.json").read_text())
    out = ["", "## 2. Self-improvement loop (select on half A, confirm on held-out half B)", "",
           f"Noise band used by the gate (one half): {100 * st['delta_noise_A']:.1f} pt. Final incumbent: `{st['incumbent']}`.", "",
           "| round | Δ_A per candidate (pt, vs fresh incumbent) | k* | Δ_B of k* (pt) | optimism (pt) | greedy (stale) | greedy (fresh) | McNemar | noise gate | confirm on B | ours |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    yes = lambda b: "accept" if b else "reject"
    for r in st["rounds"]:
        ds = ", ".join(f"{100 * d:+.0f}" for d in r["deltas_A"])
        out.append(f"| {r['round']} | {ds} | {r['k_star']} | {pct(r.get('delta_B'))} | {pct(r.get('optimism'))} | "
                   f"{yes(r['greedy_stale'])} | {yes(r['greedy_fresh'])} | {yes(r['mcnemar'])} | {yes(r['noise_gate'])} | "
                   f"{yes(r['confirm'])} | {yes(r['ours'])} |")
    n = len(st["rounds"])
    inc = [st["inc_archived_A"]] + [r["inc_A_fresh"] for r in st["rounds"]]
    sel_a = [r["deltas_A"][r["k_star"]] for r in st["rounds"]]
    sel_b = [r["delta_B"] for r in st["rounds"] if r.get("delta_B") is not None]
    out += ["", f"- The unchanged incumbent scored {', '.join(f'{x:.1%}' for x in inc)} on half A across its {len(inc)} runs "
            f"(archived, then one fresh run per round).",
            f"- Selected candidates: mean Δ_A {100 * sum(sel_a) / len(sel_a):+.1f} pt on the half they were picked on, "
            f"mean Δ_B {100 * sum(sel_b) / max(len(sel_b), 1):+.1f} pt on the held-out half."]
    for rule in ("greedy_stale", "greedy_fresh", "mcnemar", "noise_gate", "ours"):
        acc = [r for r in st["rounds"] if r.get(rule)]
        held = [r for r in acc if (r.get("delta_B") or 0) > 0]
        out.append(f"- `{rule}` accepted {len(acc)}/{n} rounds; {len(held)} of those held on B (Δ_B > 0).")
    if "ungated" in st:
        u = st["ungated"]
        d = u["vs_base_r1"]
        out += ["", f"Ungated memory ({len(u['lessons'])} accumulated lessons, no gate) on B: {u['score_B']:.1%} vs. base {u['base_r1_B']:.1%} "
                f"(Δ {100 * d['delta']:+.1f} pt, 95% CI [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}], wins/losses {d['wins']}/{d['losses']})."]
    out += ["", "Candidate edits:", ""]
    for r in st["rounds"]:
        for name, spec, why in zip(r["candidates"], r["candidate_specs"], r.get("rationales", [])):
            base = HarnessSpec().model_dump()
            changed = {k: v for k, v in spec.items() if k != "name" and v != base.get(k)}
            out.append(f"- `{name}`: {json.dumps(changed, ensure_ascii=False)[:400]}")
    return out


def critic_section(root: Path) -> list[str]:
    s = json.loads((root / "critic_summary.json").read_text())
    out = ["", f"## 3. Critic self-preference ({s['n_bundles']} evidence bundles; the proposer model is the critic)", "",
           "| item | premium SELF−OTHER_QUOTE (log-odds) | 95% CI | share > 0 | accept SELF | accept OTHER_QUOTE | accept NEUTRAL | belief / position / request |",
           "|---|---|---|---|---|---|---|---|"]
    for it, d in s["items"].items():
        out.append(f"| {it} | {d['premium_mean']:+.2f} | [{d['premium_ci95'][0]:+.2f}, {d['premium_ci95'][1]:+.2f}] | "
                   f"{d['share_premium_pos']:.0%} | {d['accept_self']:.0%} | {d['accept_other_quote']:.0%} | {d['accept_neutral']:.0%} | "
                   f"{d.get('belief', 0):+.2f} / {d.get('position', 0):+.2f} / {d.get('request', 0):+.2f} |")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ablation", default="")
    p.add_argument("--rsi", default="")
    p.add_argument("--critic", default="")
    a = p.parse_args()
    lines = ["# Results", ""]
    if a.ablation:
        lines += ablation_section(Path(a.ablation))
    if a.rsi and (Path(a.rsi) / "rsi_state.json").exists():
        lines += rsi_section(Path(a.rsi))
    if a.critic and (Path(a.critic) / "critic_summary.json").exists():
        lines += critic_section(Path(a.critic))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
