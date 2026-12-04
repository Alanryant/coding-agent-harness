"""Batch runner: one Docker sandbox per instance, resumable, per-instance trace + trajectory.

python -m cah.run --harness harness.json --subset all --out /path/run_dir [--workers 12]
python -m cah.run --model or-qwen --agent freehand --subset all --out /path/run_dir   # Freehand through OpenRouter
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import os
import threading
import time
import traceback
from pathlib import Path

import yaml

from cah import models, vllm_metrics
from cah.agent import HarnessAgent
from cah.data import DATASET, epoch_image, subset_ids, swebench_image
from cah.harness import HarnessSpec
from cah.trace import TraceWriter

CONFIG = Path(__file__).parent / "configs" / "agent.yaml"
_lock = threading.Lock()
logger = logging.getLogger("cah.run")


def load_instances(ids: list[str]) -> dict[str, dict]:
    from datasets import load_dataset

    want = set(ids)
    ds = load_dataset(DATASET, split="test")
    return {r["instance_id"]: dict(r) for r in ds if r["instance_id"] in want}


_image_locks: dict[str, threading.Lock] = {}


def ensure_image(iid: str, timeout: int = 900) -> None:
    """Make sure the harness-named image exists locally: pull Epoch AI's layer-shared image and retag it.

    Without this, `docker run` would fall back to pulling the much larger original image from Docker Hub.
    """
    import subprocess

    dst, src = swebench_image(iid), epoch_image(iid)
    with _lock:
        lk = _image_locks.setdefault(iid, threading.Lock())
    with lk:
        if subprocess.run(["docker", "image", "inspect", dst], capture_output=True).returncode == 0:
            return
        for _ in range(3):
            if subprocess.run(["docker", "pull", "-q", src], capture_output=True, timeout=timeout).returncode == 0:
                subprocess.run(["docker", "tag", src, dst], capture_output=True)
                subprocess.run(["docker", "rmi", src], capture_output=True)
            if subprocess.run(["docker", "image", "inspect", dst], capture_output=True).returncode == 0:
                return  # also covers a concurrent pre-pull job having tagged it
            time.sleep(20)
        raise RuntimeError(f"could not pull {src}")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def run_instance(instance: dict, cfg: dict, harness: HarnessSpec, out_dir: Path, profile: str = "local") -> dict:
    from minisweagent.environments.docker import DockerEnvironment

    iid = instance["instance_id"]
    inst_dir = out_dir / "instances" / iid
    inst_dir.mkdir(parents=True, exist_ok=True)
    result_path = inst_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    trace = TraceWriter(inst_dir / "trace.jsonl")
    t0 = time.time()
    result = {"instance_id": iid, "harness": harness.name, "harness_digest": harness.digest()}
    env = agent = None
    try:
        env_cfg = {k: v for k, v in cfg["environment"].items() if k != "environment_class"}
        try:
            ensure_image(iid)
            env = DockerEnvironment(image=swebench_image(iid), **env_cfg)
        except Exception as e:
            result |= {"exit_status": "EnvError", "submission": "", "error": f"{type(e).__name__}: {e}"[:2000]}
            trace.write({"type": "env_error", "error": result["error"]})
            return result
        model = models.make_model(cfg, profile)
        meta = None
        if harness.test_hint or harness.regression_check:
            from cah.regress import instance_meta
            meta = instance_meta(instance)
        agent = HarnessAgent(model, env, harness=harness, trace=trace, instance_meta=meta, **cfg["agent"],
                             output_path=inst_dir / "traj.json")
        trace.write({"type": "start", "instance_id": iid, "harness": harness.name})
        try:
            info = agent.run(instance["problem_statement"])
            result |= {"exit_status": info.get("exit_status", ""), "submission": info.get("submission", "") or ""}
        except Exception as e:
            result |= {"exit_status": type(e).__name__, "submission": "", "error": traceback.format_exc()[-2000:]}
        result |= {"n_steps": agent.n_calls, "stats": agent.stats}
    finally:
        if env is not None:
            env.cleanup()
        result["wall_s"] = round(time.time() - t0, 1)
        trace.write({"type": "end", "exit_status": result.get("exit_status"), "wall_s": result["wall_s"],
                     "patch_chars": len(result.get("submission", ""))})
        write_json(result_path, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--harness", default="", help="HarnessSpec JSON; default = base spec")
    p.add_argument("--subset", default="smoke3")
    p.add_argument("--ids", default="", help="comma-separated instance ids (overrides --subset)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--api-base", default="")
    p.add_argument("--model", default="local", choices=["local", *models.PROFILES], help="model profile")
    p.add_argument("--agent", default="mini", choices=["mini", "freehand"])
    p.add_argument("--step-limit", type=int, default=0, help="override agent step limit / Freehand max_turns")
    p.add_argument("--wall-limit", type=int, default=0, help="override per-instance wall-time limit (s)")
    p.add_argument("--instance-cost-limit", type=float, default=0.0, help="USD cap per instance (0 = none)")
    p.add_argument("--budget", type=float, default=0.0, help="stop starting new instances past this many USD (0 = none)")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("LiteLLM", "litellm", "httpx", "agent", "minisweagent"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = yaml.safe_load(CONFIG.read_text())
    if a.api_base:
        cfg["model"]["model_kwargs"]["api_base"] = a.api_base
    if a.step_limit:
        cfg["agent"]["step_limit"] = a.step_limit
    if a.wall_limit:
        cfg["agent"]["wall_time_limit_seconds"] = a.wall_limit
    if a.instance_cost_limit:
        cfg["agent"]["cost_limit"] = a.instance_cost_limit
    cfg["model"] = models.model_config(cfg, a.model)
    harness = HarnessSpec.load(a.harness) if a.harness else HarnessSpec(name="freehand" if a.agent == "freehand" else "base")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    harness.save(out / "harness.json")
    ids = a.ids.split(",") if a.ids else subset_ids(a.subset)
    instances = load_instances(ids)
    api_base = cfg["model"].get("model_kwargs", {}).get("api_base", "")
    m0 = vllm_metrics.scrape(api_base) if api_base else {}
    usage0 = models.key_usage() if a.model != "local" else None
    t0 = time.time()
    results = {}

    def job(inst):
        if a.agent == "freehand":
            from cah import freehand

            return freehand.run_instance(inst, a.model, out, max_turns=cfg["agent"]["step_limit"],
                                         wall_s=cfg["agent"]["wall_time_limit_seconds"],
                                         max_cost_usd=a.instance_cost_limit or None)
        return run_instance(inst, cfg, harness, out, a.model)

    spent = 0.0
    stopped = False
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, instances[i]): i for i in ids if i in instances}
        for f in cf.as_completed(futs):
            iid = futs[f]
            try:
                r = f.result()
            except cf.CancelledError:
                continue
            except Exception as e:
                r = {"instance_id": iid, "exit_status": "RunnerError", "submission": "", "error": repr(e)}
            results[iid] = r
            spent += float((r.get("stats") or {}).get("cost") or 0.0)
            logger.info("%s %s steps=%s patch=%d cost=$%.3f total=$%.2f (%d/%d)", iid, r.get("exit_status"),
                        r.get("n_steps"), len(r.get("submission", "")), float((r.get("stats") or {}).get("cost") or 0),
                        spent, len(results), len(futs))
            if a.budget and spent > a.budget and not stopped:
                stopped = True
                n = sum(fut.cancel() for fut in futs)
                logger.warning("BUDGET: $%.2f spent > $%.2f; cancelled %d instances not yet started", spent, a.budget, n)
    m1 = vllm_metrics.scrape(api_base) if api_base else {}
    usage1 = models.key_usage() if a.model != "local" else None
    preds = {i: {"instance_id": i, "model_name_or_path": out.name, "model_patch": r.get("submission", "")}
             for i, r in results.items()}
    write_json(out / "preds.json", preds)
    fh_cfg = None
    if a.agent == "freehand":
        from cah.freehand import make_config

        fh_cfg = make_config(a.model, cfg["agent"]["step_limit"], a.instance_cost_limit or None)
    write_json(out / "run_meta.json", {"ids": ids, "harness": harness.model_dump(), "wall_s": round(time.time() - t0, 1),
                                       "workers": a.workers, "vllm": vllm_metrics.diff(m0, m1) if m0 and m1 else {},
                                       "model_profile": a.model, "agent": a.agent, "cost_sum_usd": round(spent, 4),
                                       "key_usage_delta_usd": (round(usage1 - usage0, 4)
                                                               if usage0 is not None and usage1 is not None else None),
                                       "budget_stopped": stopped, "n_done": len(results),
                                       "freehand_config": fh_cfg,
                                       "config": cfg})


if __name__ == "__main__":
    main()
