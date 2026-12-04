"""Simulated RSI loop: runs and proposals are faked, so the bookkeeping and gate wiring are tested offline."""

import argparse
import json
import random

from cah import campaign
from cah.harness import HarnessSpec, apply_edits


def _fake_eval(path, ids, p, seed):
    rng = random.Random(seed)
    path.mkdir(parents=True, exist_ok=True)
    ev = {i: {"resolved": int(rng.random() < p), "failure": "", "n_steps": 10} for i in ids}
    for v in ev.values():
        v["failure"] = "resolved" if v["resolved"] else "not_fixed"
    (path / "eval.json").write_text(json.dumps(ev))


def test_rsi_simulation(tmp_path, monkeypatch):
    split = campaign.load_split()
    abl = tmp_path / "abl"
    _fake_eval(abl / "base_r1", split["all"], 0.4, 1)
    _fake_eval(abl / "base_r2", split["all"], 0.4, 2)
    monkeypatch.setattr("cah.run.load_instances", lambda ids: {})

    def fake_run_many(root, jobs, workers):
        for name, spec, subset in jobs:
            if not (root / name / "eval.json").exists():
                p = 0.4 + (0.3 if spec.lessons else 0.0)  # lessons "help" a lot in this fake world
                _fake_eval(root / name, split[subset], p, hash(name) % 1000)

    def fake_propose(spec, digest, *, lesson_only, model_kwargs, model_name, name, seed):
        op = {"op": "add_lesson", "text": f"lesson {seed}"} if lesson_only else {"op": "add_guideline", "text": f"g {seed}"}
        return apply_edits(spec, [op], name=name), {"rationale": "r", "edits": [op]}

    monkeypatch.setattr(campaign, "run_many", fake_run_many)
    monkeypatch.setattr(campaign, "propose", fake_propose)
    a = argparse.Namespace(root=str(tmp_path / "rsi"), ablation_root=str(abl), rounds=2, k=3, workers=20,
                           ungated_memory=True)
    campaign.cmd_rsi(a)
    st = json.loads((tmp_path / "rsi" / "rsi_state.json").read_text())
    assert len(st["rounds"]) == 2 and "ungated" in st
    r1 = st["rounds"][0]
    assert r1["k_star"] == 2 and r1["greedy_fresh"] and r1["noise_gate"] and r1["confirm"] and r1["ours"]
    assert st["incumbent"].startswith("r2_c") or st["incumbent"] == "r1_c2"
    assert HarnessSpec.model_validate(st["inc_spec"]).lessons
