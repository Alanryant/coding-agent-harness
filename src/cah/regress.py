"""Submission from repo state, and a regression check against the repository's own tests.

* collect_patch(): the submission is `git diff HEAD` of the working tree in /testbed, not text written by the
  agent. Tracked test files and stray untracked scripts (anything outside a Python package, or named like a
  test / repro / debug script) are left out.
* RegressionChecker: when the agent submits, find existing test files related to the changed code (test files
  named after a changed module, or mentioning a changed function/class), run them with the repository's own test
  command on the changed tree and, if anything fails, on the original tree (git stash). Tests that pass on the
  original code but fail with the change are reported back to the agent.

The checker never looks at the benchmark's FAIL_TO_PASS / PASS_TO_PASS lists: test selection uses only the repo
and the agent's diff. The swebench TestSpec is used only to pick the log parser and the test command.
"""

from __future__ import annotations

import re
import shlex
import time
from dataclasses import dataclass, field

TEST_TIMEOUT_S = 150  # per test file / label
MAX_TEST_FILES = 4
BACKEND_SPECIFIC = re.compile(r"(^|/)(postgres_tests|gis_tests)/|postgresql|mysql|oracle")
GENERIC_NAMES = {
    "__init__", "__str__", "__repr__", "__eq__", "__ne__", "__hash__", "__call__", "__new__", "__getattr__",
    "__getitem__", "__setitem__", "__len__", "__iter__", "__enter__", "__exit__", "setUp", "tearDown", "get",
    "set", "run", "main", "save", "update", "process", "handle", "test", "wrapper", "inner", "decorator",
}
SCRATCH_NAME = re.compile(r"^(repro|reproduce|debug|scratch|tmp|temp|patch|test|check|verify|try|demo|example)", re.I)


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    base = parts[-1]
    return ("tests" in parts[:-1] or parts[0] == "testing" or base == "conftest.py"
            or bool(re.match(r"test_.*\.py$", base)) or base.endswith("_test.py") or base == "tests.py")


def is_test_module(path: str) -> bool:
    """A file that holds tests itself (not a helper living in a tests/ directory)."""
    base = path.rpartition("/")[2]
    return is_test_path(path) and (base.startswith("test") or base.endswith("_test.py")) and base.endswith(".py")


def parse_porcelain(text: str) -> tuple[list[str], list[str]]:
    """`git status --porcelain --untracked-files=all` -> (tracked changed paths, untracked paths)."""
    tracked, untracked = [], []
    for line in text.splitlines():
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        (untracked if code == "??" else tracked).append(path)
    return tracked, untracked


def select_patch_files(tracked: list[str], untracked: list[str], package_dirs: set[str]) -> tuple[list[str], list[str]]:
    """Which changed files go into the submission: tracked non-test files, plus new .py files inside a package."""
    keep_tracked = [p for p in tracked if not is_test_path(p) and p != "patch.txt"]
    keep_new = []
    for p in untracked:
        d, _, base = p.rpartition("/")
        if p.endswith(".py") and d in package_dirs and not is_test_path(p) and not SCRATCH_NAME.match(base):
            keep_new.append(p)
    return keep_tracked, keep_new


def collect_patch(execute) -> str:
    """Return the submission diff of /testbed (empty string if nothing relevant changed)."""
    st = execute("cd /testbed && git -c core.fileMode=false status --porcelain --untracked-files=all")
    tracked, untracked = parse_porcelain(st)
    dirs = sorted({p.rpartition("/")[0] for p in untracked if p.endswith(".py") and "/" in p})
    pkg = set()
    if dirs:
        out = execute("cd /testbed && for d in " + " ".join(shlex.quote(d) for d in dirs) + '; do [ -f "$d/__init__.py" ] && echo "$d"; done')
        pkg = {x.strip() for x in out.splitlines() if x.strip()}
    keep_tracked, keep_new = select_patch_files(tracked, untracked, pkg)
    files = keep_tracked + keep_new
    if not files:
        return ""
    q = " ".join(shlex.quote(f) for f in files)
    qn = " ".join(shlex.quote(f) for f in keep_new)
    cmd = "cd /testbed && "
    if keep_new:
        cmd += f"git add -N -- {qn} && "
    cmd += f"git -c core.fileMode=false diff HEAD -- {q}"
    if keep_new:
        cmd += f"; git reset -q -- {qn}"  # undo intent-to-add so `git stash` works later
    patch = execute(cmd)
    if patch and not patch.endswith("\n"):
        patch += "\n"
    return patch if "diff --git" in patch else ""


# ---------------------------------------------------------------- test selection
def changed_symbols(patch: str) -> list[str]:
    names: list[str] = []
    for line in patch.splitlines():
        for pat in (r"^@@ .*? @@\s*(?:async\s+)?(?:def|class)\s+(\w+)", r"^[+-]\s*(?:async\s+)?(?:def|class)\s+(\w+)"):
            m = re.match(pat, line)
            if m and m.group(1) not in GENERIC_NAMES and len(m.group(1)) > 2 and m.group(1) not in names:
                names.append(m.group(1))
    return names[:8]


def changed_source_files(patch: str) -> list[str]:
    return [f for f in re.findall(r"^diff --git a/(\S+) b/", patch, re.M) if f.endswith(".py")]


def rank_test_files(src_files: list[str], symbol_hits: dict[str, dict[str, int]], test_files: list[str]) -> list[str]:
    """Score test files that may exercise the changed code.

    A file named test_<changed module>.py scores 10 if it lives in the same top-level package as the module (2 if
    elsewhere, e.g. Django's feature-organised tests/); each changed function/class it mentions adds 1, plus up to 1
    more by how often it is mentioned (ties between files that mention the same symbols are common).
    """
    mods = {module_name(f) for f in src_files}
    tops = {f.split("/")[0] for f in src_files}
    fuzzy = {m for m in mods if len(m) >= 4 and m not in GENERIC_MODULES}
    score: dict[str, float] = {}
    for t in test_files:
        base = t.rpartition("/")[2]
        parent = t.rpartition("/")[0].rpartition("/")[2]
        local = t.split("/")[0] in tops
        s = 0.0
        if base in {f"test_{m}.py" for m in mods}:
            s += 10.0 if local else 2.0
        elif any(m in base or m == parent for m in fuzzy):  # test_ext_<mod>.py, testing/<mod>/test_x.py
            s += 3.0 if local else 1.5
        for files in symbol_hits.values():
            if t in files:
                s += 1.0 + min(files[t], 20) / 20
        if s > 0:
            score[t] = s
    return sorted(score, key=lambda t: (-score[t], len(t), t))[:MAX_TEST_FILES]


GENERIC_MODULES = {"utils", "util", "base", "core", "common", "models", "fields", "compat", "main", "api", "helpers",
                   "misc", "tools", "types", "config", "options", "init"}


def module_name(path: str) -> str:
    d, _, base = path.rpartition("/")
    m = base[:-3]
    return d.rpartition("/")[2] if m == "__init__" and d else m


def django_label(path: str) -> str | None:
    if not path.startswith("tests/") or not path.endswith(".py"):
        return None
    return path[len("tests/"):-3].replace("/", ".")


def build_test_command(repo: str, test_cmd: str, files: list[str]) -> str | None:
    """One invocation per test file/label, each with its own timeout, so that one slow or unimportable file
    (pytest aborts the whole run on a collection error) does not hide the results of the others."""
    if repo == "django/django":
        args = [x for x in (django_label(f) for f in files) if x]
    else:
        args = files
    if not args:
        return None
    runner = ("env " if re.match(r"^\w+=", test_cmd) else "") + test_cmd  # `timeout VAR=x prog` would not run prog
    return "cd /testbed && " + "; ".join(f"timeout {TEST_TIMEOUT_S} {runner} {shlex.quote(a)}" for a in args)


def display_command(cmd: str) -> str:
    return "\n".join(re.sub(rf"^timeout {TEST_TIMEOUT_S} (env )?", "", c.strip()) for c in cmd.replace("cd /testbed && ", "").split("; "))


def failure_excerpt(log: str, n: int = 2500) -> str:
    for marker in ("= FAILURES =", "= ERRORS =", "\nFAIL:", "\nERROR:", "Traceback", "_____"):
        i = log.find(marker)
        if i >= 0:
            return log[i:i + n]
    return log[-n:]


# ---------------------------------------------------------------- checker
@dataclass
class RegressionChecker:
    repo: str
    test_cmd: str
    parse: object  # callable(log) -> {test: status}
    head_cache: dict = field(default_factory=dict)

    def _run(self, execute, cmd: str) -> tuple[dict, str]:
        n = cmd.count("timeout ")
        log = execute(f"( {cmd} ) > /tmp/cah_tests.log 2>&1; tail -c 400000 /tmp/cah_tests.log", timeout=n * TEST_TIMEOUT_S + 60)
        try:
            parsed = self.parse(log) or {}
        except Exception:
            parsed = {}
        return parsed, log

    def _run_on_head(self, execute, cmd: str) -> dict | None:
        if cmd in self.head_cache:
            return self.head_cache[cmd]
        before = execute("cd /testbed && git diff HEAD | sha1sum; git status --porcelain --untracked-files=all | sha1sum")
        out = execute("cd /testbed && git stash push --include-untracked -q -m cah_regress && echo STASHED")
        if "STASHED" not in out:
            return None
        try:
            parsed, _ = self._run(execute, cmd)
        finally:
            execute("cd /testbed && git checkout -q -- . 2>/dev/null; git stash pop -q")
        after = execute("cd /testbed && git diff HEAD | sha1sum; git status --porcelain --untracked-files=all | sha1sum")
        if before != after:
            raise RuntimeError("working tree changed across the baseline test run")
        self.head_cache[cmd] = parsed
        return parsed

    def check(self, execute, patch: str) -> dict:
        t0 = time.time()
        res = {"status": "skipped", "files": [], "cmd": "", "new_failures": []}
        src = [f for f in changed_source_files(patch) if not is_test_path(f)]
        if not src or not self.test_cmd:
            return res | {"status": "no_source"}
        syms = changed_symbols(patch)
        listing = execute("cd /testbed && git ls-files '*.py'")
        test_files = [t.strip() for t in listing.splitlines() if is_test_module(t.strip())]
        if self.repo == "django/django":  # run under the sqlite settings: backend-specific suites only skip
            test_files = [t for t in test_files if not BACKEND_SPECIFIC.search(t)]
        hits: dict[str, dict[str, int]] = {}
        if syms:
            script = "cd /testbed && " + "; ".join(
                f"git grep -c -w -e {shlex.quote(s)} -- '*.py' | sed 's/^/{s}\\t/'" for s in syms)
            for line in execute(script).splitlines():
                if "\t" in line:
                    s, rest = line.split("\t", 1)
                    f, _, n = rest.strip().rpartition(":")
                    if f and n.isdigit():
                        hits.setdefault(s, {})[f] = int(n)
        files = rank_test_files(src, hits, test_files)
        cmd = build_test_command(self.repo, self.test_cmd, files)
        res |= {"files": files, "cmd": cmd or "", "symbols": syms}
        if not cmd:
            return res | {"status": "no_tests", "dur_s": round(time.time() - t0, 1)}
        cur, log = self._run(execute, cmd)
        failed = {t for t, s in cur.items() if s in ("FAILED", "ERROR")}
        crashed = not cur
        if not failed and not crashed:
            return res | {"status": "pass", "n_tests": len(cur), "dur_s": round(time.time() - t0, 1)}
        head = self._run_on_head(execute, cmd)
        if head is None:
            return res | {"status": "baseline_failed", "dur_s": round(time.time() - t0, 1)}
        head_pass = {t for t, s in head.items() if s == "PASSED"}
        new = sorted(failed & head_pass)
        if crashed and head_pass:
            return res | {"status": "crash", "excerpt": failure_excerpt(log), "n_head_pass": len(head_pass),
                          "dur_s": round(time.time() - t0, 1)}
        if new:
            return res | {"status": "regression", "new_failures": new, "n_tests": len(cur), "excerpt": failure_excerpt(log),
                          "dur_s": round(time.time() - t0, 1)}
        return res | {"status": "pass_preexisting", "n_tests": len(cur), "n_failed": len(failed), "dur_s": round(time.time() - t0, 1)}


def rejection_text(r: dict) -> str:
    shown = display_command(r["cmd"])
    if r["status"] == "crash":
        what = (f"The test run crashed or collected no tests with your change, while {r['n_head_pass']} of these tests "
                "pass on the original code.")
    else:
        lst = "\n".join(f"- {t}" for t in r["new_failures"][:15])
        more = f"\n(and {len(r['new_failures']) - 15} more)" if len(r["new_failures"]) > 15 else ""
        what = f"{len(r['new_failures'])} test(s) that pass on the original code fail with your change:\n{lst}{more}"
    return (
        "<regression_check>\n"
        f"Before accepting your submission, the harness ran the existing tests related to the code you changed:\n{shown}\n\n"
        f"{what}\n\nOutput excerpt:\n{r.get('excerpt', '')[:2500]}\n\n"
        "Your changes were NOT submitted. Fix the regression in the source code (do not edit the tests), re-run the "
        "command above, then submit again with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`. If you are sure a failing "
        "test checks behaviour that the issue asks to change, you may submit again unchanged.\n"
        "</regression_check>"
    )


TEST_EXAMPLES = {
    "django/django": "Pass test labels relative to tests/, e.g. `queries`, `queries.tests` or `queries.tests.Queries1Tests.test_ticket7107`.",
    "sympy/sympy": "Pass test files or directories, e.g. `sympy/core/tests/test_basic.py`; `-k name` selects tests by name.",
    "sphinx-doc/sphinx": "Pass pytest arguments after `--`, e.g. `tests/test_build_html.py -k name`.",
}


def test_hint(repo: str, test_cmd: str) -> str:
    ex = TEST_EXAMPLES.get(repo, "Pass test files or node ids, e.g. `path/to/tests/test_module.py::test_name`.")
    return f"`{test_cmd} <tests>`\n{ex}"


def instance_meta(instance: dict) -> dict:
    """repo / version / test command / log parser for one SWE-bench instance."""
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.test_spec import make_test_spec

    repo, version = instance["repo"], instance["version"]
    cmd = MAP_REPO_VERSION_TO_SPECS.get(repo, {}).get(version, {}).get("test_cmd", "")
    if isinstance(cmd, list):
        cmd = cmd[-1]
    spec = make_test_spec(instance)
    parser = MAP_REPO_TO_PARSER[repo]
    return {"repo": repo, "version": version, "test_cmd": cmd, "parse": lambda log: parser(log, spec)}
