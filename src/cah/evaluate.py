"""Score a run with the official SWE-bench harness (swebench 4.x), then classify every outcome.

python -m cah.evaluate --run /path/run_dir [--workers 12]
Writes <run>/eval.json: {instance_id: {"resolved": 0/1, "failure": <class>, ...}}.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from cah.data import DATASET

FAILURE_CLASSES = (
    "resolved",
    "env_error",
    "format_error",
    "context_overflow",
    "step_limit",
    "timeout",
    "model_error",
    "no_patch",
    "patch_apply_failed",
    "not_fixed",          # target (FAIL_TO_PASS) tests still fail, no regression
    "regression",         # broke previously passing (PASS_TO_PASS) tests
    "eval_error",
)


def classify(result: dict, report: dict | None) -> str:
    status = result.get("exit_status", "")
    patch = (result.get("submission") or "").strip()
    if report and report.get("resolved"):
        return "resolved"
    if status == "EnvError" or status == "RunnerError":
        return "env_error"
    if not patch:
        return {
            "RepeatedFormatError": "format_error",
            "ContextWindowExceededError": "context_overflow",
            "LimitsExceeded": "step_limit",
            "TimeExceeded": "timeout",
            "Submitted": "no_patch",
        }.get(status, "model_error" if status else "no_patch")
    if report is None:
        return "eval_error"
    if report.get("patch_successfully_applied") is False:
        return "patch_apply_failed"
    ts = report.get("tests_status") or {}
    p2p_fail = len((ts.get("PASS_TO_PASS") or {}).get("failure", []))
    return "regression" if p2p_fail else "not_fixed"


def run_harness(run_dir: Path, workers: int, timeout: int) -> None:
    preds = json.loads((run_dir / "preds.json").read_text())
    nonempty = [i for i, p in preds.items() if (p.get("model_patch") or "").strip()]
    if not nonempty:
        return
    cmd = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", DATASET, "--split", "test",
           "--predictions_path", str(run_dir / "preds.json"), "--instance_ids", *nonempty,
           "--max_workers", str(workers), "--run_id", run_dir.name, "--namespace", "swebench",
           "--cache_level", "instance", "--timeout", str(timeout), "--report_dir", str(run_dir)]
    with (run_dir / "eval_harness.log").open("w") as log:
        subprocess.run(cmd, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT, check=False)


def collect(run_dir: Path) -> dict:
    from cah.data import load_split

    keep = set(load_split()["all"])  # instances outside the evaluation set (e.g. excluded repos) are dropped
    preds = json.loads((run_dir / "preds.json").read_text())
    log_root = run_dir / "logs" / "run_evaluation" / run_dir.name / run_dir.name
    out = {}
    for iid in (i for i in preds if i in keep):
        result_path = run_dir / "instances" / iid / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {"exit_status": "RunnerError"}
        rep_path = log_root / iid / "report.json"
        report = json.loads(rep_path.read_text()).get(iid) if rep_path.exists() else None
        log_path = log_root / iid / "run_instance.log"
        if report is None and log_path.exists() and "Patch Apply Failed" in log_path.read_text(errors="replace"):
            report = {"resolved": False, "patch_successfully_applied": False}  # the harness writes no report here
        failure = classify(result, report)
        out[iid] = {"resolved": int(failure == "resolved"), "failure": failure, "exit_status": result.get("exit_status"),
                    "n_steps": result.get("n_steps"), "wall_s": result.get("wall_s"), "stats": result.get("stats", {}),
                    "patch_chars": len(result.get("submission") or "")}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--collect-only", action="store_true")
    a = p.parse_args(argv)
    run_dir = Path(a.run).resolve()
    if not a.collect_only:
        run_harness(run_dir, a.workers, a.timeout)
    ev = collect(run_dir)
    (run_dir / "eval.json").write_text(json.dumps(ev, indent=1))
    n = len(ev)
    r = sum(v["resolved"] for v in ev.values())
    print(f"{run_dir.name}: resolved {r}/{n} = {r / max(n, 1):.3f}")


if __name__ == "__main__":
    main()
