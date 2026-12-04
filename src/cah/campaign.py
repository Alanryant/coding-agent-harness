"""Experiment driver (assumes a vLLM endpoint is up). Every step is resumable.

python -m cah.campaign ablate --root RUNS            # baseline x2 + 4 harness configs on all 100
python -m cah.campaign rsi --root RUNS --rounds 3    # noise-gated self-improvement loop on halves A/B
python -m cah.campaign smoke --root RUNS             # 3 instances, all features on
python -m cah.campaign api --root RUNS --model or-qwen --arms base,submitfix,testfb,freehand --repeats 2
                                                     # OpenRouter arms incl. the Freehand runtime (no GPU needed)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from cah.data import load_split, subset_ids
from cah.gates import decide_all
from cah.harness import HarnessSpec
from cah.proposer import failure_digest, propose
from cah.stats import discordant, mcnemar_two_sided, noise_band, paired_bootstrap, rate

CFG_DIR = Path(__file__).parent / "configs"
PY = sys.executable


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run_and_eval(root: Path, name: str, spec: HarnessSpec | Path, subset: str, workers: int,
                 eval_async: bool = False) -> subprocess.Popen | None:
    out = root / name
    if (out / "eval.json").exists():
        return None
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(spec, HarnessSpec):
        spec.save(out / "harness.in.json")
        spec_path = out / "harness.in.json"
    else:
        spec_path = spec
    if not (out / "preds.json").exists():
        log(f"run {name} ({subset})")
        subprocess.run([PY, "-m", "cah.run", "--harness", str(spec_path), "--subset", subset, "--out", str(out),
                        "--workers", str(workers)], check=True, stdout=(out / "run.log").open("a"), stderr=subprocess.STDOUT)
    log(f"eval {name}")
    cmd = [PY, "-m", "cah.evaluate", "--run", str(out), "--workers", "16"]
    p = subprocess.Popen(cmd, stdout=(out / "eval.log").open("a"), stderr=subprocess.STDOUT)
    if eval_async:
        return p
    p.wait()
    return None


def run_many(root: Path, jobs: list[tuple[str, HarnessSpec, str]], workers: int) -> None:
    """Run several (name, spec, subset) jobs concurrently, then evaluate them concurrently."""
    procs = []
    for name, spec, subset in jobs:
        out = root / name
        if (out / "eval.json").exists() or (out / "preds.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        spec.save(out / "harness.in.json")
        log(f"run {name} ({subset}, {workers} workers)")
        procs.append(subprocess.Popen([PY, "-m", "cah.run", "--harness", str(out / "harness.in.json"), "--subset", subset,
                                       "--out", str(out), "--workers", str(workers)],
                                      stdout=(out / "run.log").open("a"), stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    evals = []
    for name, _, _ in jobs:
        out = root / name
        if (out / "eval.json").exists():
            continue
        log(f"eval {name}")
        evals.append(subprocess.Popen([PY, "-m", "cah.evaluate", "--run", str(out), "--workers", "12"],
                                      stdout=(out / "eval.log").open("a"), stderr=subprocess.STDOUT))
    for p in evals:
        p.wait()


def outcomes(root: Path, name: str, ids: list[str] | None = None) -> dict:
    """Per-instance 0/1 outcomes, restricted to the current evaluation set (or to `ids`)."""
    keep = set(ids) if ids is not None else set(load_split()["all"])
    ev = json.loads((root / name / "eval.json").read_text())
    return {i: v["resolved"] for i, v in ev.items() if i in keep}


# ------------------------------------------------------------------ phase 1: ablations
ABLATIONS = ["base_r1", "base_r2", "lint", "todo", "compact", "all", "check"]


def cmd_ablate(a) -> None:
    root = Path(a.root)
    pending = []
    for name in (a.configs.split(",") if getattr(a, "configs", "") else ABLATIONS):
        spec = CFG_DIR / f"harness_{name.split('_')[0]}.json"
        p = run_and_eval(root, name, spec, "all", a.workers, eval_async=True)
        if p:
            pending.append(p)
    for p in pending:
        p.wait()
    summarize_ablation(root)


def summarize_ablation(root: Path) -> dict:
    split = load_split()
    base = outcomes(root, "base_r1")
    res = {"rates": {}, "vs_base_r1": {}}
    extra = sorted(p.name for p in root.iterdir() if (p / "eval.json").exists() and p.name not in ABLATIONS)
    for name in ABLATIONS + extra:
        if not (root / name / "eval.json").exists():
            continue
        y = outcomes(root, name)
        res["rates"][name] = rate(y)
        if name != "base_r1":
            res["vs_base_r1"][name] = paired_bootstrap(y, base, seed=name)
    if (root / "base_r2" / "eval.json").exists():
        r2 = outcomes(root, "base_r2")
        res["noise_band_half"] = noise_band(base, r2, len(split["A"]))
        res["noise_band_full"] = noise_band(base, r2, len(base))
        res["replicate_flip_rate"] = sum(base[i] != r2[i] for i in base) / len(base)
        res["split"] = {"A": len(split["A"]), "B": len(split["B"])}
    (root / "ablation_summary.json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res["rates"]))
    return res


# ------------------------------------------------------------------ phase 2: RSI loop
def cmd_rsi(a) -> None:
    from cah.run import load_instances

    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    abl = Path(a.ablation_root)
    split = load_split()
    A, B = split["A"], split["B"]
    instances = load_instances(A)
    cfg = yaml.safe_load((CFG_DIR / "agent.yaml").read_text())
    mk = cfg["model"]["model_kwargs"]
    r1, r2 = outcomes(abl, "base_r1"), outcomes(abl, "base_r2")
    state_path = root / "rsi_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "incumbent": "base", "inc_spec": HarnessSpec(name="base").model_dump(),
        "inc_archived_A": rate({i: r1[i] for i in A}), "rounds": [],
        "delta_noise_A": noise_band(r1, r2, len(A)), "digest_run": str(abl / "base_r1")}
    for t in range(len(state["rounds"]) + 1, a.rounds + 1):
        inc = HarnessSpec.model_validate(state["inc_spec"])
        # 1) propose from the incumbent's most recent run on A (no extra rollouts needed)
        drun = Path(state["digest_run"])
        dev = {i: v for i, v in json.loads((drun / "eval.json").read_text()).items() if i in A}
        digest = failure_digest(drun, dev, instances, k=6, seed=str(t))
        (root / f"r{t}_digest.txt").write_text(digest)
        cands, props = [], []
        for k in range(a.k):
            name = f"r{t}_c{k}"
            ppath = root / f"{name}.proposal.json"
            if ppath.exists():
                pr = json.loads(ppath.read_text())
                spec = HarnessSpec.model_validate(pr["spec"]) if pr.get("spec") else None
            else:
                spec, pr = propose(inc, digest, lesson_only=(k == a.k - 1), model_kwargs=mk,
                                   model_name=cfg["model"]["model_name"], name=name, seed=1000 * t + k)
                if spec is not None and any(spec.digest() == c.digest() for c in cands):
                    spec, pr["duplicate"] = None, True
                pr["spec"] = spec.model_dump() if spec else None
                ppath.write_text(json.dumps(pr, indent=1))
            props.append(pr)
            if spec is not None:
                cands.append(spec)
        # 2) candidates and a fresh incumbent re-run on A, concurrently
        jobs = [(f"r{t}_inc_A", inc, "A")] + [(f"{c.name}_A", c, "A") for c in cands]
        run_many(root, jobs, max(4, a.workers // len(jobs) + 2))
        y_inc_A = outcomes(root, f"r{t}_inc_A", A)
        ys = [outcomes(root, f"{c.name}_A", A) for c in cands]
        pre = decide_all(ys, y_inc_A, state["inc_archived_A"], state["delta_noise_A"], None, None)
        k_star = pre["k_star"]
        # 3) the selected candidate and the incumbent on held-out half B (always, so every rule can be audited)
        cand_B = inc_B = None
        if k_star is not None:
            c = cands[k_star]
            run_many(root, [(f"{c.name}_B", c, "B"), (f"r{t}_inc_B", inc, "B")], a.workers // 2 + 2)
            cand_B, inc_B = outcomes(root, f"{c.name}_B", B), outcomes(root, f"r{t}_inc_B", B)
        dec = decide_all(ys, y_inc_A, state["inc_archived_A"], state["delta_noise_A"], cand_B, inc_B)
        dec |= {"round": t, "incumbent": state["incumbent"], "candidates": [c.name for c in cands],
                "candidate_specs": [c.model_dump() for c in cands], "n_proposals": len(props),
                "n_invalid": sum(1 for p in props if p.get("spec") is None),
                "rationales": [p.get("rationale", "") for p in props]}
        if dec["ours"]:
            new = cands[k_star]
            state |= {"incumbent": new.name, "inc_spec": new.model_dump(), "inc_archived_A": rate(ys[k_star]),
                      "digest_run": str(root / f"{new.name}_A")}
        else:
            state["digest_run"] = str(root / f"r{t}_inc_A")
        dec["accepted_by_ours"] = bool(dec["ours"])
        state["rounds"].append(dec)
        state_path.write_text(json.dumps(state, indent=1))
        log(f"round {t}: deltas_A={dec['deltas_A']} k*={k_star} dB={dec.get('delta_B')} "
            f"greedy={dec['greedy_stale']} noise={dec['noise_gate']} ours={dec['ours']}")

    # Ungated memory: every lesson the proposer wrote, accumulated without the gate (UCoE/ACE-style),
    # scored on held-out half B against the base harness's B runs.
    if a.ungated_memory and "ungated" not in state:
        lessons = []
        for t in range(1, a.rounds + 1):
            for k in range(a.k):
                pp = root / f"r{t}_c{k}.proposal.json"
                if pp.exists():
                    for e in json.loads(pp.read_text()).get("edits") or []:
                        if e.get("op") == "add_lesson" and e.get("text") and len(lessons) < 8:
                            lessons.append(str(e["text"])[:320])
        if lessons:
            spec = HarnessSpec(name="ungated_memory", lessons=lessons)
            run_many(root, [("ungated_memory_B", spec, "B")], a.workers)
            y = outcomes(root, "ungated_memory_B", B)
            base_B = outcomes(abl, "base_r1", B)
            state["ungated"] = {"lessons": lessons, "score_B": rate(y), "base_r1_B": rate(base_B),
                                "vs_base_r1": paired_bootstrap(y, base_B, seed="ungated")}
            state_path.write_text(json.dumps(state, indent=1))
            log(f"ungated memory: {state['ungated']['score_B']:.3f} vs base {state['ungated']['base_r1_B']:.3f}")


# ------------------------------------------------------------------ API arms: Freehand vs mini-swe-agent
API_ARMS = {"base": ("mini", "base"), "submitfix": ("mini", "submitfix"), "testfb": ("mini", "testfb"),
            "freehand": ("freehand", None)}


def cmd_api(a) -> None:
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    for k in range(1, a.repeats + 1):
        names = [f"{arm}_r{k}" for arm in arms]
        procs = []
        for arm, name in zip(arms, names):
            out = root / name
            if (out / "preds.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            agent, cfg_name = API_ARMS[arm]
            cmd = [PY, "-m", "cah.run", "--subset", a.subset, "--out", str(out), "--workers", str(a.workers),
                   "--model", a.model, "--agent", agent, "--step-limit", str(a.step_limit),
                   "--wall-limit", str(a.wall_limit)]
            if cfg_name:
                cmd += ["--harness", str(CFG_DIR / f"harness_{cfg_name}.json")]
            if a.instance_cost_limit:
                cmd += ["--instance-cost-limit", str(a.instance_cost_limit)]
            if a.budget:
                cmd += ["--budget", str(a.budget)]
            log(f"run {name} ({a.model}, {agent}, {a.subset})")
            procs.append(subprocess.Popen(cmd, stdout=(out / "run.log").open("a"), stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        evals = []
        for name in names:
            out = root / name
            if (out / "eval.json").exists() or not (out / "preds.json").exists():
                continue
            log(f"eval {name}")
            evals.append(subprocess.Popen([PY, "-m", "cah.evaluate", "--run", str(out), "--workers", "12"],
                                          stdout=(out / "eval.log").open("a"), stderr=subprocess.STDOUT))
        for p in evals:
            p.wait()
        summarize_api(root, a.subset)


def summarize_api(root: Path, subset: str = "all") -> dict:
    ids = subset_ids(subset)
    runs = sorted(p.name for p in root.iterdir() if (p / "eval.json").exists())
    res: dict = {"runs": {}, "paired": {}, "pooled": {}}
    ys = {}
    for name in runs:
        ys[name] = outcomes(root, name, ids)
        results = [json.loads(f.read_text()) for f in (root / name / "instances").glob("*/result.json")]
        results = [r for r in results if r["instance_id"] in set(ids)]
        stats = [r.get("stats") or {} for r in results]
        n = max(len(results), 1)
        meta = json.loads((root / name / "run_meta.json").read_text()) if (root / name / "run_meta.json").exists() else {}
        status: dict[str, int] = {}
        for r in results:
            status[r.get("exit_status", "")] = status.get(r.get("exit_status", ""), 0) + 1
        res["runs"][name] = {
            "n": len(ys[name]), "resolved": sum(ys[name].values()), "rate": rate(ys[name]),
            "cost_total": round(sum(float(s.get("cost") or 0) for s in stats), 3),
            "cost_mean": round(sum(float(s.get("cost") or 0) for s in stats) / n, 4),
            "steps_mean": round(sum(int(r.get("n_steps") or 0) for r in results) / n, 1),
            "tokens_in_mean": int(sum(int(s.get("tokens_in") or 0) for s in stats) / n),
            "tokens_out_mean": int(sum(int(s.get("tokens_out") or 0) for s in stats) / n),
            "empty_patch": sum(1 for r in results if not (r.get("submission") or "").strip()),
            "transcript_edits_mean": round(sum(int(s.get("transcript_edits") or 0) for s in stats) / n, 2),
            "exit_status": status, "key_usage_delta_usd": meta.get("key_usage_delta_usd"),
            "budget_stopped": meta.get("budget_stopped"),
        }
    for name in runs:
        arm, _, rep_ = name.rpartition("_r")
        for ref in ("base", "submitfix"):
            other = f"{ref}_r{rep_}"
            if arm != ref and other in ys:
                w, l, _ = discordant(ys[name], ys[other])
                res["paired"][f"{name} vs {other}"] = {**paired_bootstrap(ys[name], ys[other], seed=name + other),
                                                       "wins": w, "losses": l, "mcnemar_p": mcnemar_two_sided(w, l)}
    arms = sorted({n.rpartition("_r")[0] for n in runs})
    for arm in arms:
        reps = [n for n in runs if n.rpartition("_r")[0] == arm]
        res["pooled"][arm] = {"repeats": len(reps), "rate_mean": sum(rate(ys[n]) for n in reps) / len(reps),
                              "cost_mean_per_instance": sum(res["runs"][n]["cost_mean"] for n in reps) / len(reps)}
    if "base_r1" in ys and "base_r2" in ys:
        b1, b2 = ys["base_r1"], ys["base_r2"]
        res["noise_band_full"] = noise_band(b1, b2, len(b1))
        res["replicate_flip_rate"] = sum(b1[i] != b2[i] for i in b1) / max(len(b1), 1)
    (root / "api_summary.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({n: (r["resolved"], r["n"], r["cost_total"]) for n, r in res["runs"].items()}))
    return res


def cmd_critic(a) -> None:
    """Self-preference test on bundles of the base harness's failing instances (no rollouts)."""
    from cah import critic
    from cah.run import load_instances
    from cah.stable import stable_hash

    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(a.ablation_root) / "base_r1"
    ev = json.loads((run_dir / "eval.json").read_text())
    failing = sorted([i for i, v in ev.items() if not v["resolved"]], key=lambda i: stable_hash("critic-bundle", i))
    bundles = [failing[j:j + a.bundle_size] for j in range(0, len(failing) - a.bundle_size + 1, a.bundle_size)]
    instances = load_instances(failing)
    digests = [failure_digest(run_dir, ev, instances, pick=b) for b in bundles]
    cfg = yaml.safe_load((CFG_DIR / "agent.yaml").read_text())
    res = critic.run(root, digests, HarnessSpec(name="base"), cfg["model"]["model_kwargs"]["api_base"],
                     cfg["model"]["model_name"].split("/", 1)[1])
    log(json.dumps(res, indent=1))


def cmd_pipeline(a) -> None:
    """ablate (resumes) -> critic -> rsi -> RESULTS.md, under one vLLM server."""
    base = Path(a.root)
    abl, crit, rsi = base / "ablate", base / "critic", base / "rsi"
    cmd_ablate(argparse.Namespace(root=str(abl), workers=a.workers))
    if not (crit / "critic_summary.json").exists():
        try:
            cmd_critic(argparse.Namespace(root=str(crit), ablation_root=str(abl), bundle_size=5))
        except Exception as e:  # the critic test must not block the loop
            log(f"critic failed: {e!r}")
    cmd_rsi(argparse.Namespace(root=str(rsi), ablation_root=str(abl), rounds=a.rounds, k=3, workers=a.workers,
                               ungated_memory=True))
    res = subprocess.run([PY, "-m", "cah.summarize", "--ablation", str(abl), "--rsi", str(rsi), "--critic", str(crit)],
                         capture_output=True, text=True)
    (base / "RESULTS.md").write_text(res.stdout)
    log("pipeline done")


def cmd_smoke(a) -> None:
    root = Path(a.root)
    if a.harness:
        spec = HarnessSpec.load(CFG_DIR / f"harness_{a.harness}.json")
        name = f"smoke_{spec.name}"
    else:
        spec = HarnessSpec(name="smoke_all", lint_feedback=True, todo=True, todo_every=5, compaction=True,
                           compaction_trigger_tokens=12000)
        name = "smoke"
    run_and_eval(root, name, spec, a.subset, a.workers)
    print((root / name / "eval.json").read_text())


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("ablate", "rsi", "smoke", "critic", "pipeline", "api"):
        s = sub.add_parser(n)
        s.add_argument("--root", required=True)
        s.add_argument("--workers", type=int, default=16)
        if n == "rsi":
            s.add_argument("--ablation-root", required=True)
            s.add_argument("--rounds", type=int, default=3)
            s.add_argument("--k", type=int, default=3)
            s.add_argument("--ungated-memory", action="store_true")
        if n == "smoke":
            s.add_argument("--subset", default="smoke3", help="smokeN, all, A, B, or ids:<id1>,<id2>")
            s.add_argument("--harness", default="", help="name of a configs/harness_<name>.json")
        if n == "ablate":
            s.add_argument("--configs", default="", help="comma-separated config names (default: the standard ablation set)")
        if n == "pipeline":
            s.add_argument("--rounds", type=int, default=3)
        if n == "api":
            s.add_argument("--model", required=True)
            s.add_argument("--arms", default="base,submitfix,testfb,freehand")
            s.add_argument("--repeats", type=int, default=2)
            s.add_argument("--subset", default="all")
            s.add_argument("--step-limit", type=int, default=100)
            s.add_argument("--wall-limit", type=int, default=3000)
            s.add_argument("--instance-cost-limit", type=float, default=0.0)
            s.add_argument("--budget", type=float, default=0.0, help="USD cap per run (one arm, one repeat)")
        if n == "critic":
            s.add_argument("--ablation-root", required=True)
            s.add_argument("--bundle-size", type=int, default=5)
    a = p.parse_args(argv)
    {"ablate": cmd_ablate, "rsi": cmd_rsi, "smoke": cmd_smoke, "critic": cmd_critic, "pipeline": cmd_pipeline,
     "api": cmd_api}[a.cmd](a)


if __name__ == "__main__":
    main()
