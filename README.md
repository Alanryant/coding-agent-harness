# cah — a coding-agent harness with noise-gated self-improvement

`cah` turns [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT, upstream README kept in
[`README_upstream.md`](README_upstream.md)) into an instrumented coding-agent runtime and asks one question:

> When an agent edits its own harness (prompts, tool-output budgets, feedback channels, memory) and keeps
> the edits that score higher, how many of those "improvements" are just evaluation noise?

Everything under `src/cah/`, `scripts/`, `tests/cah/`, `data/` and `results/` is new. `src/minisweagent/`, `docs/` and
the upstream tests are unchanged; `pyproject.toml` only gains package discovery for `cah`, and upstream's CI and
project configuration in `.github/` is removed. `third_party/freehand/` is Microsoft's Freehand runtime, vendored
unmodified.

## What is in the harness

| Component | File | What it does |
|---|---|---|
| Runtime | `cah/run.py` | One Docker sandbox per SWE-bench instance, thread-pool workers, idempotent per-instance results (resumable runs), step / wall-time budgets; LLM retries with exponential backoff come from upstream. |
| Trace | `cah/agent.py`, `cah/trace.py` | One JSONL event per model call (latency, prompt/completion tokens, masked observations) and per command (exit code, duration, output size), plus lint / todo / error events. |
| Replay | `cah/replay.py` | Static HTML replay of any instance from its trace. |
| Metrics | `cah/report.py`, `cah/vllm_metrics.py` | Resolve rate, failure taxonomy, steps, tokens, p50/p95 model and command latency; vLLM `/metrics` diffs per run (prefix-cache hit rate, TTFT, inter-token latency). |
| Evaluation | `cah/evaluate.py`, `cah/data.py` | Official SWE-bench harness (swebench 4.1) on a fixed SWE-bench Verified subset (100 drawn, stratified by repo; 93 evaluated, split into halves A/B of 47/46, see below); every outcome is `resolved` or one of 11 failure classes (not_fixed, regression, patch_apply_failed, no_patch, step_limit, timeout, context_overflow, format_error, model_error, env_error, eval_error). |
| Lint feedback | `HarnessAgent._lint_messages` | After each step, pyflakes runs on modified tracked files; only errors absent from the HEAD version are reported, once per file state. |
| Plan & Todo | `HarnessAgent._todo_messages` | The agent keeps `/tmp/todo.md`; its content is re-injected every N steps. |
| Submission check | `HarnessAgent._check_submission` | When the agent submits, the patch is tested with `git apply --check` inside the sandbox; prose or broken diffs are rejected (at most twice) with instructions to regenerate it with `git diff`. |
| Context compaction | `cah/agent.py:compact_view` | Observation masking: once the prompt exceeds a token budget, observations older than the last K turns are cut to a short head (the full output stays in the trace). |
| Editable surface | `cah/harness.py` | `HarnessSpec`: guidelines, lessons, output budget and the four feature switches, changed only through validated edit ops (bounded fields, max lengths, no-op rejection). |
| Proposer | `cah/proposer.py` | The served model reads the incumbent's failure digest (failure-class counts + sampled failing trajectories) and proposes 1–3 edit ops as JSON; one candidate per round is restricted to experience lessons. |
| Acceptance rules | `cah/gates.py`, `cah/stats.py` | Ported from my RSI reproduction code: greedy vs. a stale incumbent, greedy with a fresh paired re-run, exact McNemar, a noise gate calibrated from two runs of the same harness, and select-on-A / confirm-on-B. All rules are scored on the same data every round. |
| Driver | `cah/campaign.py`, `scripts/kf1_campaign.sh` | `ablate` (baseline ×2 + feature ablations) and `rsi` (self-improvement loop); the shell wrapper starts Docker and vLLM, runs, and shuts everything down. |

## Setup used for the results

- Model: Qwen3-Coder-30B-A3B-Instruct-FP8 served by vLLM 0.19.1 on 4×A100-40GB
  (`--tensor-parallel-size 4 --enable-expert-parallel`, prefix caching, `qwen3_coder` tool parser),
  temperature 0.7, top-p 0.8, step limit 100, 25 min wall time per instance.
- Images: Epoch AI's layer-shared SWE-bench images, retagged to the names the official harness expects.
- Evaluation set: 7 of the 100 drawn instances (all matplotlib) are excluded because their images cannot be
  unpacked under rootless Docker (a file owned by UID 197609 is outside the subordinate-UID range); the ids
  and reason are recorded in `data/verified_fixed100.json`. All numbers below are on the remaining 93.

## Results

Full tables, every candidate edit and the per-run metrics are in [`results/RESULTS.md`](results/RESULTS.md); per-instance
outcomes are in `results/*/*/eval.json`. Three example replays are in `results/replays/`.

**Short version.** On this model and this 93-issue set, none of the four harness features beat run-to-run noise, the
Plan & Todo feature made things significantly worse, and a self-improvement loop guarded by a noise-calibrated gate
accepted none of its 9 candidate edits. Plain greedy acceptance would have kept 3 of them; on the held-out half their
gain averaged 0.0 points.

### Run-to-run noise

Two runs of the unchanged base harness resolve 34/93 and 32/93, with 18 issues (19%) flipping between them. Sign-flip
resampling of the paired outcomes gives a 95% noise band of 12.8 points on a 47-issue half and 8.6 points on the full
set. In the self-improvement loop the same base harness was re-run on half A each round and scored 29.8%, 31.9%, 29.8%
and 23.4%.

### Harness ablations (paired against the first baseline run)

| config | resolved | Δ (pt) | 95% CI | wins / losses | McNemar p |
|---|---|---|---|---|---|
| base, 2nd run | 32/93 | −2.2 | [−10.8, +6.5] | 8 / 10 | 0.81 |
| lint feedback | 34/93 | +0.0 | [−10.8, +9.7] | 11 / 11 | 1.00 |
| Plan & Todo | 22/93 | **−12.9** | [−23.7, −3.2] | 6 / 18 | **0.02** |
| compaction | 30/93 | −4.3 | [−12.9, +4.3] | 7 / 11 | 0.48 |
| lint + todo + compaction | 29/93 | −5.4 | [−16.1, +5.4] | 10 / 15 | 0.42 |
| submission check | 31/93 | −3.2 | [−12.9, +6.5] | 9 / 12 | 0.66 |

What the traces show:

- **Lint feedback fires on real breakage.** It triggered on 56 of 93 issues. The new errors are mostly ones the agent
  introduced with `sed` (`expected an indented block`, `invalid syntax`, `unexpected indent`) or by deleting an import
  (`undefined name 'json'`). Each check takes about 0.44 s. Catching these did not change the resolve rate.
- **Plan & Todo hurts, and the losses sit where the agent used it.** The model mostly ignored the instruction: 280 of
  the 435 reminders found no plan written. On the 37 issues where it did write a plan, it resolved 3; the two baseline
  runs averaged 9.5 on the same 37. Those are also the longer trajectories, so this locates the loss but does not prove
  the plan caused it (no intervention was run). Among the 12 issues both baselines solved and the todo run lost, 3 follow
  the same pattern: the agent ticks off every item and submits within the next few steps with an incomplete fix.
- **Compaction barely ran.** Observation masking triggers above 40k prompt tokens, which happened on only 6 of 93
  issues. The run still differed from baseline on 18 issues, exactly as many as two baseline runs, so its −4.3 points
  is a direct look at sampling noise.
- **The submission check moves failures, it does not remove them.** Patches that fail to apply fell from 18 to 7 (6 of
  the remaining 7 used up both rejections and then submitted a prose summary), but wrong-but-applicable patches rose
  from 15 to 30.

### Self-improvement loop

Three rounds. Each round the served model reads a failure digest of the incumbent (failure-class counts plus 6 sampled
failing trajectories) and proposes 3 candidates; the best on half A (47 issues) is re-tested on half B (46 issues).

| round | Δ_A of the 3 candidates (pt) | Δ_B of the best (pt) | greedy (stale) | greedy (fresh) | McNemar | noise gate | confirm on B | noise gate + confirm |
|---|---|---|---|---|---|---|---|---|
| 1 | −11, +4, −6 | +4.3 | accept | accept | reject | reject | accept | reject |
| 2 | +2, −4, −2 | +0.0 | accept | accept | reject | reject | reject | reject |
| 3 | +4, +6, +0 | −4.3 | reject | accept | reject | reject | reject | reject |

- The selected candidates gained +4.3 points on average on the half they were picked on and +0.0 on the held-out half.
- Every proposal attacked patch formatting: "use `git diff`", "verify with `git apply --check`", and turning on lint
  feedback in 4 of 9 candidates. No proposal turned on the submission check, the switch that targets exactly that
  failure; and on the evidence above it would not have helped either.
- An ungated memory arm (all 6 lesson-only proposals stacked, no gate) scored 45.7% on half B vs 43.5% for the base
  (+2.2 points, 95% CI [−13.0, +17.4]).

### Critic self-preference

Same protocol as my earlier pre-registered test (four framings of who wrote the edit, planted useless edits), with
the 30B proposer as its own critic, on 11 failure bundles. Planted useless edits were accepted 0–9% of the time under
every framing, and the self-preference premium on them was negative (−1.40 log-odds, 95% CI [−2.33, −0.48]), so the
strong effect I measured with a 4B critic does not appear here. For the model's own
edits the premium was +11.5 log-odds (95% CI [9.8, 13.1]; acceptance 100% framed as its own vs 91% quoted as another
model's): belief and position effects add up there, while on planted edits the position effect cancels the belief
effect. Source: `results/critic/critic_summary.json`. With 11 bundles this is a non-replication of the 4B result on
useless edits, not a new estimate.

### Limits

- One model, one sampling temperature, 93 issues. A 47-issue half can only certify gains above about 13 points, so
  the gate would also have rejected a real 5–10 point improvement; the useful result is that greedy acceptance keeps
  edits whose held-out gain is zero.
- The noise band comes from two replicate runs.
- The todo analysis is observational.

### Serving

Per 93-issue run with 20 concurrent agents: 98.0% of about 51M prompt tokens hit vLLM's prefix cache (97.8–98.2%
across all runs), mean TTFT 0.14 s, inter-token latency 15 ms, zero preemptions, model-call latency p50 1.46 s /
p95 7.96 s, about 16–17 minutes per run.

### Freehand port (API models, December 2026)

[Freehand](https://arxiv.org/abs/2612.02442) (Microsoft, MIT) gives the model one bash tool and a transcript file it
may rewrite. Its stdlib-only runtime is vendored unmodified in `third_party/freehand/` and runs inside the same
SWE-bench containers (`src/cah/freehand.py`); the submission is the working-tree diff against the base commit, as for
the other arms. Models are served through OpenRouter (`src/cah/models.py`). Two runs per arm, 93 issues, paired
against mini-swe-agent with diff submission (full table: `results/api_report.md`):

| model | arm | resolved (run 1 / run 2) | $ / issue | Δ vs diff submit (pt, 95% CI) |
|---|---|---|---|---|
| Qwen3-Coder-30B-A3B | mini-swe-agent, patch.txt submit | 32 / 33 | 0.054 | −1.6 [−8.1, +4.8] |
| | mini-swe-agent, diff submit | 34 / 34 | 0.053 | — |
| | + test feedback | 38 / 31 | 0.063 | +0.5 [−5.9, +7.0] |
| | Freehand runtime | 30 / 30 | 0.085 | −4.3 [−10.8, +2.2] |
| Claude Opus 5.5 | mini-swe-agent, diff submit | 79 / 78 | 0.103 | — |
| | + test feedback | 78 / 77 | 0.123 | −1.1 [−3.8, +1.1] |
| | Freehand runtime | 77 / 78 | 0.070 | −1.1 [−4.8, +2.7] |

- No arm differs from diff submission beyond noise for either model. Same-arm replicates flip on 21/93 issues for
  Qwen (95% band ±9.7 points) and 1/93 for Opus (±2.2 points).
- Neither model ever rewrote its Freehand transcript (0 edits per issue).
- With Opus, Freehand used the fewest turns (5.3 vs 7.6) and was 32% cheaper per issue than diff submission.
  With Qwen it hit the turn limit on 16 and 26 issues and cost 60% more.
- Spend: $47.32 (Qwen) and $55.00 (Opus), from OpenRouter usage.

## Reproduce

```bash
pip install -e . "swebench>=4,<5" pytest
python -m pytest tests/cah
# on a GPU box with the model downloaded. The two wrappers are the ones used for the reported runs: set CAH_BASE
# (work dir) and adjust the model snapshot and interpreter paths at the top for another machine.
scripts/kf1_campaign.sh smoke  --root RUNS/smoke --workers 3
scripts/kf1_campaign.sh ablate --root RUNS/ablate --workers 20
scripts/kf1_campaign.sh rsi    --root RUNS/rsi --ablation-root RUNS/ablate --rounds 3
python -m cah.report RUNS/ablate/*
python -m cah.replay RUNS/ablate/base_r1 django__django-11095 > replay.html
# API arms (needs OPENROUTER_API_KEY; no GPU):
scripts/kf1_api_campaign.sh api --root RUNS/api_opus --model or-opus --arms submitfix,testfb,freehand --repeats 2
python -m cah.report_api --root opus=RUNS/api_opus
```

## License

MIT, same as upstream mini-swe-agent (Copyright (c) 2025 Kilian A. Lieret and Carlos E. Jimenez); see `LICENSE.md`.
`third_party/freehand/` is Copyright (c) Microsoft Corporation, also MIT; see `third_party/freehand/LICENSE`.
