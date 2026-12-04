from cah.regress import (RegressionChecker, build_test_command, changed_symbols, collect_patch, django_label,
                         is_test_path, parse_porcelain, rank_test_files, rejection_text, select_patch_files)

PATCH = """diff --git a/django/db/models/lookups.py b/django/db/models/lookups.py
index 1..2 100644
--- a/django/db/models/lookups.py
+++ b/django/db/models/lookups.py
@@ -10,7 +10,7 @@ class In(FieldGetDbPrepValueIterableMixin, BuiltinLookup):
     def process_rhs(self, compiler, connection):
-        x = 1
+        x = 2
@@ -40,3 +40,4 @@ def get_prep_lookup(self):
+def _helper_quote(value):
"""


def test_is_test_module():
    from cah.regress import is_test_module
    assert is_test_module("tests/queries/tests.py") and is_test_module("tests/lookup/test_lookups.py")
    assert not is_test_module("tests/gis_tests/admin.py") and not is_test_module("pkg/tests/__init__.py")


def test_is_test_path():
    assert is_test_path("tests/queries/tests.py")
    assert is_test_path("sympy/core/tests/test_basic.py")
    assert is_test_path("testing/test_mark.py")
    assert not is_test_path("django/test/utils.py")  # source package named `test`
    assert not is_test_path("src/_pytest/mark/structures.py")


def test_porcelain_and_selection():
    st = " M django/db/models/lookups.py\n M tests/lookup/tests.py\n?? reproduce.py\n?? django/db/models/newmod.py\n?? django/db/models/test_scratch.py\nR  a.py -> django/x.py\n"
    tracked, untracked = parse_porcelain(st)
    assert tracked == ["django/db/models/lookups.py", "tests/lookup/tests.py", "django/x.py"]
    keep_t, keep_n = select_patch_files(tracked, untracked, {"django/db/models"})
    assert keep_t == ["django/db/models/lookups.py", "django/x.py"]
    assert keep_n == ["django/db/models/newmod.py"]  # repro script at root and test-like file dropped


def test_collect_patch_uses_git_diff():
    calls = []

    def ex(cmd, timeout=120):
        calls.append(cmd)
        if "status --porcelain" in cmd:
            return " M pkg/a.py\n?? reproduce.py\n"
        if "diff HEAD" in cmd:
            return "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-a\n+b"
        return ""

    p = collect_patch(ex)
    assert p.endswith("\n") and "pkg/a.py" in p and "reproduce" not in calls[-1]


def test_symbols_and_ranking():
    syms = changed_symbols(PATCH)
    # `In` is too short to grep for; process_rhs only appears in a hunk body, not on a def line
    assert syms == ["get_prep_lookup", "_helper_quote"]
    tests = ["tests/lookup/tests.py", "tests/queries/tests.py", "tests/lookups/test_lookups.py"]
    hits = {"_helper_quote": {"tests/lookup/tests.py": 9, "tests/queries/tests.py": 1},
            "get_prep_lookup": {"tests/lookup/tests.py": 2}}
    ranked = rank_test_files(["django/db/models/lookups.py"], hits, tests)
    assert ranked[0] == "tests/lookup/tests.py"  # mentions both changed symbols, often
    assert ranked[1] == "tests/lookups/test_lookups.py"  # named after the module, but outside the django/ package
    # in a package-local layout the module-named test file wins
    assert rank_test_files(["pkg/units/quantity.py"], {}, ["pkg/units/tests/test_quantity.py", "other/tests/test_quantity.py"])[0] \
        == "pkg/units/tests/test_quantity.py"


def test_commands():
    assert django_label("tests/model_fields/test_jsonfield.py") == "model_fields.test_jsonfield"
    c = build_test_command("django/django", "./tests/runtests.py --verbosity 2", ["tests/lookup/tests.py"])
    assert c.endswith("./tests/runtests.py --verbosity 2 lookup.tests")
    c = build_test_command("astropy/astropy", "pytest -rA", ["a/tests/test_q.py", "b/tests/test_r.py"])
    assert c == "cd /testbed && timeout 150 pytest -rA a/tests/test_q.py; timeout 150 pytest -rA b/tests/test_r.py"
    c = build_test_command("sympy/sympy", "PYTHONWARNINGS='ignore' bin/test -C", ["sympy/core/tests/test_basic.py"])
    assert "timeout 150 env PYTHONWARNINGS='ignore' bin/test -C sympy/core/tests/test_basic.py" in c
    from cah.regress import display_command
    assert display_command(c) == "PYTHONWARNINGS='ignore' bin/test -C sympy/core/tests/test_basic.py"


def test_fuzzy_module_match():
    tests = ["tests/test_ext_inheritance_diagram.py", "tests/test_build.py", "testing/logging/test_fixture.py"]
    assert rank_test_files(["sphinx/ext/inheritance_diagram.py"], {}, tests) == ["tests/test_ext_inheritance_diagram.py"]
    assert rank_test_files(["src/_pytest/logging.py"], {}, tests) == ["testing/logging/test_fixture.py"]
    assert rank_test_files(["pkg/utils.py"], {}, ["tests/test_utils_more.py"]) == []  # generic names: exact match only


def test_checker_reports_only_new_failures():
    state = {"stashed": False}

    def parse(log):
        if "HEADRUN" in log:
            return {"t_ok": "PASSED", "t_old": "FAILED", "t_new": "PASSED"}
        return {"t_ok": "PASSED", "t_old": "FAILED", "t_new": "FAILED"}

    def ex(cmd, timeout=120):
        if "ls-files" in cmd:
            return "pkg/tests/test_a.py\npkg/a.py\n"
        if "git grep" in cmd:
            return "f\tpkg/tests/test_a.py:3\n"
        if "stash push" in cmd:
            state["stashed"] = True
            return "STASHED"
        if "stash pop" in cmd:
            state["stashed"] = False
            return ""
        if "sha1sum" in cmd:
            return "same"
        if "cah_tests.log" in cmd:
            return "HEADRUN" if state["stashed"] else "CURRENT"
        return ""

    ck = RegressionChecker("astropy/astropy", "pytest -rA", parse)
    patch = "diff --git a/pkg/a.py b/pkg/a.py\n@@ -1 +1 @@ def f():\n-a\n+b\n"
    r = ck.check(ex, patch)
    assert r["status"] == "regression" and r["new_failures"] == ["t_new"] and r["files"] == ["pkg/tests/test_a.py"]
    assert "t_new" in rejection_text(r) and "t_old" not in rejection_text(r)
