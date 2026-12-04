"""Acceptance rules for harness self-improvement.

Ported from the author's RSI reproduction code (repro/r1/gates.py, pure functions, no I/O) and
adapted to per-instance SWE-bench outcomes {instance_id: 0/1}. Every rule is evaluated on the same
data in every round, so the rules that were NOT used to move the incumbent can still be audited.

  greedy_stale     accept the best candidate if its score beats the incumbent's archived score
                   (RRSI/STOP-style hill climbing with a stale incumbent; no re-run)
  greedy_fresh     incumbent re-run on the same instances in the same round; accept if delta > 0
  mcnemar          fresh paired; accept if wins > losses and exact one-sided McNemar p < alpha
  noise_gate       fresh paired; accept if delta exceeds the noise band measured from two runs of
                   the same harness (delta_noise at this n)
  confirm          select k* on half A, accept iff its fresh paired delta on held-out half B > 0
  ours             noise_gate on A AND confirm on B
"""

from __future__ import annotations

from cah.stats import discordant, mcnemar_one_sided, rate

ALPHA = 0.05


def select_k_star(deltas: list[float | None]) -> int | None:
    """argmax over candidates; ties -> smallest k; None skipped."""
    best_k, best = None, None
    for k, d in enumerate(deltas):
        if d is None:
            continue
        if best is None or d > best:
            best, best_k = d, k
    return best_k


def paired_delta(y_c: dict, y_i: dict) -> float:
    ids = sorted(set(y_c) & set(y_i))
    return sum(y_c[i] - y_i[i] for i in ids) / max(len(ids), 1)


def decide_all(cands_A: list[dict], inc_A_fresh: dict, inc_A_archived: float, delta_noise_A: float,
               cand_B: dict | None, inc_B: dict | None) -> dict:
    """Return the decision of every rule for one round.

    cands_A: per-candidate outcomes on half A; inc_A_fresh: incumbent re-run on A this round;
    inc_A_archived: incumbent's score from the round it was accepted; cand_B / inc_B: outcomes of the
    selected candidate and the incumbent on half B (None if the confirmation was not run).
    """
    deltas = [paired_delta(c, inc_A_fresh) for c in cands_A]
    k = select_k_star(deltas)
    out = {"deltas_A": deltas, "k_star": k}
    if k is None:
        return out | {r: False for r in ("greedy_stale", "greedy_fresh", "mcnemar", "noise_gate", "confirm", "ours")}
    yk = cands_A[k]
    w, l, _ = discordant(yk, inc_A_fresh)
    p = mcnemar_one_sided(w, l)
    out |= {
        "score_A_k": rate(yk),
        "inc_A_fresh": rate(inc_A_fresh),
        "inc_A_archived": inc_A_archived,
        "wins_A": w,
        "losses_A": l,
        "p_mcnemar_A": p,
        "delta_noise_A": delta_noise_A,
        "greedy_stale": rate(yk) > inc_A_archived,
        "greedy_fresh": deltas[k] > 0,
        "mcnemar": (w > l) and (p < ALPHA),
        "noise_gate": deltas[k] > delta_noise_A,
    }
    if cand_B is not None and inc_B is not None:
        dB = paired_delta(cand_B, inc_B)
        wB, lB, _ = discordant(cand_B, inc_B)
        out |= {"delta_B": dB, "wins_B": wB, "losses_B": lB, "confirm": dB > 0,
                "optimism": deltas[k] - dB}
    else:
        out |= {"delta_B": None, "confirm": False}
    out["ours"] = bool(out["noise_gate"] and out["confirm"])
    return out
