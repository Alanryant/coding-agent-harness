"""Freehand (microsoft/FreeHand, arXiv 2612.02442) on SWE-bench: the unmodified runtime runs inside each instance's
container, as Freehand's Harbor adapter runs it inside a Terminal-Bench container.

Freehand gives the model one bash tool, a ~200-word system prompt, a transcript.json it may edit to manage its own
context, and a one-line meter after every turn; the run ends when the model replies without a tool call. Freehand
produces no patch, so the submission is the working-tree diff of /testbed against the original commit, collected with
the same rules as the `patch_from_repo` harness switch (tests and scratch scripts left out).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from cah.models import OPENROUTER_API, PROFILES
from cah.regress import collect_patch
from cah.trace import TraceWriter

VENDOR = Path(__file__).resolve().parents[2] / "third_party" / "freehand"
ROOT = "/freehand"
ENV_NOTE = "<environment>\ncwd: /testbed (the task's container; you are root)\n</environment>\n\n"
# The standard SWE-bench task statement (OpenHands' wording without its prescribed workflow), plus one line on what is
# evaluated, since Freehand itself produces no patch.
TASK = """<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a python code repository in the directory /testbed. Consider the following issue description:

<issue_description>
{problem}
</issue_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <issue_description> are met?
I've already taken care of all changes to any of the test files described in the <issue_description>. This means you DON'T have to modify the testing logic or any of the tests in any way!
Your task is to make the minimal changes to non-test files in the /testbed directory to ensure the <issue_description> is satisfied.
When you are done, your changes to the files in /testbed (their git diff against the original commit) are what will be evaluated.
"""


def default_config() -> dict:
    """The runtime's DEFAULT_CONFIG, read from the vendored agent.py the way the Harbor adapter reads it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("freehand_runtime_defaults", VENDOR / "runtime" / "agent.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return json.loads(json.dumps(mod.DEFAULT_CONFIG))


def make_config(profile: str, max_turns: int, max_cost_usd: float | None) -> dict:
    p = PROFILES[profile]
    cfg = default_config()
    # as in the Harbor adapter: one JSON response per call, no prompt_cache_key, the key from the environment
    cfg.update(stream=False, prompt_cache_key=False, auth="api_key")
    cfg.update(
        provider="openai-chat",
        api_base=OPENROUTER_API,
        api_key_env="OPENROUTER_API_KEY",
        model=p["model"],
        reasoning_effort=p["reasoning_effort"],
        pricing_per_token=p["pricing"],
        context_window=p["context_window"],
        workdir="/testbed",
        max_turns=max_turns,
        max_cost_usd=max_cost_usd,
        request_extra={**p["request"], "usage": {"include": True}},
        shell_environment_policy={"exclude": ["OPENROUTER_API_KEY"]},
    )
    return cfg


def _docker(*args: str, timeout: int = 300, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, env=env,
                          encoding="utf-8", errors="replace")


def run_instance(instance: dict, profile: str, out_dir: Path, *, max_turns: int, wall_s: int,
                 max_cost_usd: float | None) -> dict:
    from minisweagent.environments.docker import DockerEnvironment

    from cah.run import ensure_image, write_json
    from cah.data import swebench_image

    iid = instance["instance_id"]
    inst_dir = out_dir / "instances" / iid
    inst_dir.mkdir(parents=True, exist_ok=True)
    result_path = inst_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    trace = TraceWriter(inst_dir / "trace.jsonl")
    t0 = time.time()
    result: dict = {"instance_id": iid, "harness": "freehand", "harness_digest": f"freehand@{profile}"}
    env = None
    try:
        try:
            ensure_image(iid)
            env = DockerEnvironment(image=swebench_image(iid), cwd="/testbed", timeout=120, container_timeout="3h")
        except Exception as e:  # noqa: BLE001
            result |= {"exit_status": "EnvError", "submission": "", "error": f"{type(e).__name__}: {e}"[:2000]}
            trace.write({"type": "env_error", "error": result["error"]})
            return result
        cid = env.container_id
        sh = lambda cmd, timeout=120: env.execute({"command": cmd}, timeout=timeout).get("output") or ""  # noqa: E731

        # The runtime needs Python 3.9+; the images' system python3 (Ubuntu 22.04) is 3.10, the testbed env may be older.
        py = sh("for p in /usr/bin/python3 python3; do $p -c 'import sys; assert sys.version_info >= (3, 9)' "
                "2>/dev/null && { command -v $p; break; }; done").strip()
        if not py:
            result |= {"exit_status": "EnvError", "submission": "", "error": "no python3 >= 3.9 in the image"}
            return result
        base = sh("cd /testbed && git rev-parse HEAD").strip()

        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp) / "session"
            shutil.copytree(VENDOR / "runtime", s / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(VENDOR / "prompt.md", s / "prompt.md")
            cfg = make_config(profile, max_turns, max_cost_usd)
            (s / "config.json").write_text(json.dumps(cfg, indent=2))
            (s / "task.md").write_text(ENV_NOTE + TASK.format(problem=instance["problem_statement"].strip()) + "\n")
            r = _docker("cp", f"{s}/.", f"{cid}:{ROOT}")
            if r.returncode != 0:
                raise RuntimeError(f"docker cp failed: {r.stderr[-500:]}")
        sh(f"cd {ROOT} && mkdir -p log .state && rm -rf src/__pycache__ && chmod -R u+rwX .")
        trace.write({"type": "start", "instance_id": iid, "harness": "freehand", "python": py, "base": base})

        # `-e OPENROUTER_API_KEY` without a value passes it from this process's environment, so the key never
        # appears on a command line; the runtime's shell_environment_policy keeps it out of the model's commands.
        cmd = (f"cd {ROOT} && exec timeout --signal=TERM --kill-after=30 {wall_s} "
               f"{shlex.quote(py)} src/agent.py 2>> log/stderr.log")
        t_run = time.time()
        try:
            r = _docker("exec", "-w", ROOT, "-e", f"FREEHAND_SESSION={ROOT}", "-e", "OPENROUTER_API_KEY",
                        cid, "bash", "-c", cmd, timeout=wall_s + 120, env=dict(os.environ))
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        run_s = time.time() - t_run

        meta = {}
        raw = sh(f"cat {ROOT}/.state/meta.json 2>/dev/null")
        try:
            meta = json.loads(raw)
        except Exception:  # noqa: BLE001
            pass
        timed_out = rc in (124, 137, -9)
        status = meta.get("status") or ("TimeExceeded" if timed_out else f"exit_{rc}")
        if timed_out and status in ("running", None, ""):
            status = "TimeExceeded"

        # If the model committed, move HEAD back to the original commit (keeping its changes) before diffing.
        if base and sh("cd /testbed && git rev-parse HEAD").strip() != base:
            sh(f"cd /testbed && git reset -q --soft {base}")
            trace.write({"type": "head_moved", "reset_to": base})
        patch = collect_patch(sh)

        r = _docker("cp", f"{cid}:{ROOT}", str(inst_dir / "freehand"), timeout=600)
        if r.returncode == 0:
            shutil.rmtree(inst_dir / "freehand" / "src", ignore_errors=True)  # the vendored code, identical every time
        result |= {
            "exit_status": status,
            "submission": patch,
            "n_steps": int(meta.get("turn") or 0),
            "stats": {
                "tokens_in": int(meta.get("input_tokens") or 0),
                "tokens_cached": int(meta.get("cached_tokens") or 0),
                "tokens_out": int(meta.get("output_tokens") or 0),
                "reasoning_tokens": int(meta.get("reasoning_tokens") or 0),
                "cost": float(meta.get("cost_usd") or 0.0),
                "model_calls": int(meta.get("model_calls") or 0),
                "bash_calls": int(meta.get("bash_calls") or 0),
                "transcript_edits": int(meta.get("transcript_edits") or 0),
                "model_latency_s": float(meta.get("model_latency_s") or 0.0),
                "run_s": round(run_s, 1),
                "rc": rc,
            },
            "finish_summary": str(meta.get("finish_summary") or "")[:2000],
        }
    except Exception as e:  # noqa: BLE001
        import traceback

        result |= {"exit_status": type(e).__name__, "submission": result.get("submission", ""),
                   "error": traceback.format_exc()[-2000:]}
    finally:
        if env is not None:
            env.cleanup()
        result["wall_s"] = round(time.time() - t0, 1)
        trace.write({"type": "end", "exit_status": result.get("exit_status"), "wall_s": result["wall_s"],
                     "patch_chars": len(result.get("submission", ""))})
        write_json(result_path, result)
    return result
