import pytest

from cah.agent import compact_view, parse_lint_output
from cah.data import half_split, stratified_select
from cah.evaluate import classify
from cah.gates import decide_all, select_k_star
from cah.harness import EditError, HarnessSpec, apply_edits
from cah.stats import binom_sf_ge, mcnemar_one_sided, noise_band, paired_bootstrap


def test_apply_edits_and_validation():
    s = HarnessSpec()
    c = apply_edits(s, [{"op": "add_guideline", "text": "Run the failing test first."},
                        {"op": "set", "field": "obs_max_chars", "value": 4000}], name="c1")
    assert c.guidelines == ["Run the failing test first."] and c.obs_max_chars == 4000 and c.name == "c1"
    assert s.guidelines == []  # incumbent untouched
    with pytest.raises(EditError):
        apply_edits(s, [{"op": "set", "field": "obs_max_chars", "value": 10}])
    with pytest.raises(EditError):
        apply_edits(s, [{"op": "set", "field": "step_limit", "value": 500}])
    with pytest.raises(EditError):
        apply_edits(s, [{"op": "set", "field": "obs_max_chars", "value": 10000}])  # no-op
    assert "Lessons from earlier tasks" in apply_edits(s, [{"op": "add_lesson", "text": "x"}]).render_extra()


def test_lint_only_reports_new_errors():
    out = """@@FILE pkg/a.py 1234abcd
pkg/a.py:10:5: undefined name 'foo'
pkg/a.py:3:1: 'os' imported but unused
pkg/a.py:20:1: undefined name 'bar'
@@BASE
<stdin>:18:1: undefined name 'bar'
"""
    r = parse_lint_output(out)
    assert r["pkg/a.py"]["new"] == ["pkg/a.py:10:5: undefined name 'foo'"]
    assert r["pkg/a.py"]["hash"] == "1234abcd"


def test_compaction_keeps_recent_and_header():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task" * 200}]
    for k in range(10):
        msgs += [{"role": "assistant", "content": f"a{k}"}, {"role": "tool", "content": "x" * 1000}]
    view, n = compact_view(msgs, keep_last=3)
    assert n == 7 and view[1]["content"] == msgs[1]["content"]
    assert view[-1]["content"] == "x" * 1000 and "elided" in view[3]["content"]
    assert msgs[3]["content"] == "x" * 1000  # original untouched


def test_classify():
    assert classify({"exit_status": "Submitted", "submission": "diff"}, {"resolved": True}) == "resolved"
    assert classify({"exit_status": "LimitsExceeded", "submission": ""}, None) == "step_limit"
    assert classify({"exit_status": "Submitted", "submission": "d"},
                    {"resolved": False, "patch_successfully_applied": True,
                     "tests_status": {"PASS_TO_PASS": {"failure": ["t"]}}}) == "regression"
    assert classify({"exit_status": "Submitted", "submission": "d"},
                    {"resolved": False, "patch_successfully_applied": False}) == "patch_apply_failed"


def test_split_is_stratified_and_disjoint():
    by_repo = {"r1": [f"a{i}" for i in range(60)], "r2": [f"b{i}" for i in range(30)], "r3": ["c0"] * 0 + [f"c{i}" for i in range(10)]}
    chosen = stratified_select(by_repo, 10)
    assert len(chosen) == 10 and sum(x.startswith("a") for x in chosen) == 6
    repo_of = {i: r for r, v in by_repo.items() for i in v}
    a, b = half_split(chosen, repo_of)
    assert set(a).isdisjoint(b) and len(a) == len(b) == 5


def test_stats_and_gates():
    assert abs(binom_sf_ge(0, 5, 0.3) - 1) < 1e-12 and mcnemar_one_sided(0, 0) == 1.0
    ids = [f"i{k}" for k in range(40)]
    inc = {i: int(k % 3 == 0) for k, i in enumerate(ids)}
    better = {i: 1 if k % 3 == 0 or k % 5 == 0 else 0 for k, i in enumerate(ids)}
    pb = paired_bootstrap(better, inc, B=500)
    assert pb["delta"] > 0 and pb["losses"] == 0
    assert noise_band(inc, inc, 40, B=200) == 0.0
    assert select_k_star([None, 0.1, 0.1, -1]) == 1
    d = decide_all([inc, better], inc, 0.3, 0.05, better, inc)
    assert d["k_star"] == 1 and d["greedy_fresh"] and d["noise_gate"] and d["confirm"] and d["ours"]
    d2 = decide_all([inc, better], inc, 0.3, 0.5, better, inc)
    assert d2["greedy_fresh"] and not d2["noise_gate"] and not d2["ours"]


class _FakeEnv:
    def __init__(self, rc, out=""):
        self.rc, self.out, self.cmds = rc, out, []

    def execute(self, action, cwd="", *, timeout=None):
        self.cmds.append(action["command"])
        return {"output": self.out, "returncode": self.rc, "exception_info": ""}

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {}


def _agent(env):
    from cah.agent import HarnessAgent

    class _M:
        def get_template_vars(self, **kw):
            return {}

        def serialize(self):
            return {}

    return HarnessAgent(_M(), env, harness=HarnessSpec(submit_check=True), system_template="s", instance_template="i")


def test_submit_check_rejects_bad_patches_then_gives_up():
    from minisweagent.exceptions import Submitted

    def sub(text):
        return Submitted({"role": "exit", "content": text, "extra": {"exit_status": "Submitted", "submission": text}})

    ag = _agent(_FakeEnv(0, ""))
    assert ag._check_submission(sub("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n")) is None  # applies -> accept
    ag = _agent(_FakeEnv(1, "error: patch failed: x.py:3"))
    r1 = ag._check_submission(sub("diff --git a/x.py b/x.py\n"))
    assert r1 and "submission_rejected" in r1["output"] and "patch failed" in r1["output"]
    r2 = ag._check_submission(sub("The fix adds a method ..."))
    assert r2 and "not a unified diff" in r2["output"]
    assert ag._check_submission(sub("anything")) is None  # after two rejections, accept as is
