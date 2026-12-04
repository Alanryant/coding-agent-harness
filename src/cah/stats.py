"""Paired statistics for harness comparisons on the same instances.

All randomness is seeded through stable_hash so every reported interval is reproducible.
"""

from __future__ import annotations

import math
import random

from cah.stable import stable_hash


def binom_sf_ge(w: int, m: int, q: float) -> float:
    """P(Bin(m, q) >= w); m == 0 -> 1."""
    if m <= 0:
        return 1.0
    return float(sum(math.comb(m, k) * q**k * (1 - q) ** (m - k) for k in range(max(w, 0), m + 1)))


def discordant(y_a: dict, y_b: dict) -> tuple[int, int, list[str]]:
    """w = #{a=1, b=0}, l = #{a=0, b=1} over shared ids."""
    ids = sorted(set(y_a) & set(y_b))
    w = sum(1 for i in ids if y_a[i] == 1 and y_b[i] == 0)
    l = sum(1 for i in ids if y_a[i] == 0 and y_b[i] == 1)
    return w, l, ids


def mcnemar_one_sided(w: int, l: int) -> float:
    """Exact one-sided McNemar: P(Bin(w + l, 0.5) >= w)."""
    return binom_sf_ge(w, w + l, 0.5)


def mcnemar_two_sided(w: int, l: int) -> float:
    m = w + l
    if m == 0:
        return 1.0
    k = max(w, l)
    return min(1.0, 2 * binom_sf_ge(k, m, 0.5))


def paired_bootstrap(y_a: dict, y_b: dict, B: int = 10000, seed: str = "boot", strata: dict | None = None) -> dict:
    """Bootstrap of mean(y_a - y_b) over shared instances (optionally stratified by repo)."""
    ids = sorted(set(y_a) & set(y_b))
    d = {i: y_a[i] - y_b[i] for i in ids}
    point = sum(d.values()) / max(len(ids), 1)
    rng = random.Random(stable_hash("cah", seed, len(ids)))
    groups: dict = {}
    for i in ids:
        groups.setdefault((strata or {}).get(i, "_"), []).append(i)
    boots = []
    for _ in range(B):
        tot, n = 0.0, 0
        for g in groups.values():
            for _ in range(len(g)):
                tot += d[g[rng.randrange(len(g))]]
                n += 1
        boots.append(tot / n)
    boots.sort()
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
    w, l, _ = discordant(y_a, y_b)
    return {"n": len(ids), "delta": point, "ci95": [lo, hi], "wins": w, "losses": l,
            "p_mcnemar_two_sided": mcnemar_two_sided(w, l)}


def noise_band(rep1: dict, rep2: dict, n: int, q: float = 0.95, B: int = 20000, seed: str = "noise") -> float:
    """Null distribution of |mean difference| between two runs of the SAME harness on n instances.

    Instances are resampled with replacement and, within each instance, the two replicate outcomes
    are randomly swapped (exchangeable under the null). Returns the q-quantile of |delta|: a
    candidate whose paired gain on n instances is below this is indistinguishable from re-running.
    """
    ids = sorted(set(rep1) & set(rep2))
    rng = random.Random(stable_hash("cah", seed, n, len(ids)))
    vals = []
    for _ in range(B):
        tot = 0
        for _ in range(n):
            i = ids[rng.randrange(len(ids))]
            diff = rep1[i] - rep2[i]
            tot += diff if rng.random() < 0.5 else -diff
        vals.append(abs(tot) / n)
    vals.sort()
    return vals[int(q * B) - 1]


def rate(y: dict) -> float:
    return sum(y.values()) / max(len(y), 1)


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)
