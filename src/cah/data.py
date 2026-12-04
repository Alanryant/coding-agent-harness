"""Fixed evaluation set: 100 SWE-bench Verified instances, stratified by repo, split into halves A/B."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from cah.stable import stable_hash

DATASET = "princeton-nlp/SWE-bench_Verified"
SEED = "cah-v1"
SPLIT_FILE = Path(__file__).resolve().parents[2] / "data" / "verified_fixed100.json"


def epoch_image(instance_id: str) -> str:
    return f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{instance_id}:latest"


def swebench_image(instance_id: str) -> str:
    """Name the official harness looks up with namespace='swebench'; epoch images are retagged to it."""
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest"


def stratified_select(ids_by_repo: dict[str, list[str]], n: int, seed: str = SEED) -> list[str]:
    """Proportional allocation with largest remainders; within a repo, order by stable hash."""
    total = sum(len(v) for v in ids_by_repo.values())
    quotas = {r: n * len(v) / total for r, v in ids_by_repo.items()}
    alloc = {r: int(q) for r, q in quotas.items()}
    rest = n - sum(alloc.values())
    for r in sorted(quotas, key=lambda r: (-(quotas[r] - alloc[r]), r))[:rest]:
        alloc[r] += 1
    chosen = []
    for r in sorted(ids_by_repo):
        ordered = sorted(ids_by_repo[r], key=lambda i: stable_hash(seed, "sel", i))
        chosen += ordered[: alloc[r]]
    return chosen


def half_split(chosen: list[str], repo_of: dict[str, str], seed: str = SEED) -> tuple[list[str], list[str]]:
    """Alternate within each repo (hash order) so A and B have the same repo mix."""
    by_repo = defaultdict(list)
    for i in chosen:
        by_repo[repo_of[i]].append(i)
    a, b = [], []
    flip = 0
    for r in sorted(by_repo):
        for i in sorted(by_repo[r], key=lambda i: stable_hash(seed, "half", i)):
            (a if flip % 2 == 0 else b).append(i)
            flip += 1
    return sorted(a), sorted(b)


def build_split(n: int = 100) -> dict:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="test")
    ids_by_repo = defaultdict(list)
    repo_of = {}
    for row in ds:
        ids_by_repo[row["repo"]].append(row["instance_id"])
        repo_of[row["instance_id"]] = row["repo"]
    chosen = stratified_select(ids_by_repo, n)
    a, b = half_split(chosen, repo_of)
    counts = defaultdict(int)
    for i in chosen:
        counts[repo_of[i]] += 1
    return {"dataset": DATASET, "seed": SEED, "n": len(chosen), "repo_counts": dict(sorted(counts.items())),
            "all": sorted(chosen), "A": a, "B": b}


def load_split() -> dict:
    return json.loads(SPLIT_FILE.read_text())


def subset_ids(name: str) -> list[str]:
    if name.startswith("ids:"):
        return [x for x in name[4:].split(",") if x]
    split = load_split()
    if name in ("all", "A", "B"):
        return split[name]
    if name.startswith("smoke"):
        k = int(name[5:] or 3)
        return sorted(split["all"], key=lambda i: stable_hash(SEED, "smoke", i))[:k]
    raise ValueError(f"unknown subset {name!r}")


if __name__ == "__main__":
    split = build_split()
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    print(json.dumps(split["repo_counts"]), len(split["A"]), len(split["B"]))
