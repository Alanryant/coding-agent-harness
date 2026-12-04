## Freehand vs mini-swe-agent on SWE-bench Verified (93 instances, OpenRouter)

### qwen

| arm | resolved per run | mean | $ / instance | steps | input tok (k) | output tok (k) | empty patch |
|---|---|---|---|---|---|---|---|
| mini-swe-agent (patch.txt submit) | 32/93 / 33/93 | 34.9% | 0.054 | 55.1 | 729 | 8.2 | 17 |
| mini-swe-agent + diff submit | 34/93 / 34/93 | 36.6% | 0.053 | 54.8 | 709 | 8.2 | 11 |
| mini-swe-agent + diff submit + test feedback | 38/93 / 31/93 | 37.1% | 0.063 | 59.5 | 858 | 8.9 | 18 |
| Freehand runtime (unmodified) | 30/93 / 30/93 | 32.3% | 0.085 | 56.9 | 1170 | 10.8 | 22 |

Paired against mini-swe-agent + diff submit (per-instance mean over runs; bootstrap over instances; exact McNemar on run-1 discordant pairs):

| arm | Δ (pt) | 95% CI | wins / losses (run 1) | McNemar p |
|---|---|---|---|---|
| mini-swe-agent (patch.txt submit) | -1.6 | [-8.1, +4.8] | 8 / 10 | 0.81 |
| mini-swe-agent + diff submit + test feedback | +0.5 | [-5.9, +7.0] | 8 / 4 | 0.39 |
| Freehand runtime (unmodified) | -4.3 | [-10.8, +2.2] | 3 / 7 | 0.34 |

Same-arm replicate (mini-swe-agent (patch.txt submit)): 21/93 instances flip between runs; 95% noise band for a single-run difference on 93 instances: ±9.7 pt.

Freehand transcript edits per instance: 0.00; exit statuses: {"done": 77, "stopped_max_turns": 16}, {"done": 67, "stopped_max_turns": 26}.

Model spend for these runs (OpenRouter usage): $47.32.

### opus

| arm | resolved per run | mean | $ / instance | steps | input tok (k) | output tok (k) | empty patch |
|---|---|---|---|---|---|---|---|
| mini-swe-agent + diff submit | 79/93 / 78/93 | 84.4% | 0.103 | 7.6 | 40 | 2.5 | 0 |
| mini-swe-agent + diff submit + test feedback | 78/93 / 77/93 | 83.3% | 0.123 | 8.9 | 68 | 2.9 | 0 |
| Freehand runtime (unmodified) | 77/93 / 78/93 | 83.3% | 0.070 | 5.3 | 27 | 2.0 | 0 |

Paired against mini-swe-agent + diff submit (per-instance mean over runs; bootstrap over instances; exact McNemar on run-1 discordant pairs):

| arm | Δ (pt) | 95% CI | wins / losses (run 1) | McNemar p |
|---|---|---|---|---|
| mini-swe-agent + diff submit + test feedback | -1.1 | [-3.8, +1.1] | 1 / 2 | 1.00 |
| Freehand runtime (unmodified) | -1.1 | [-4.8, +2.7] | 1 / 3 | 0.62 |

Same-arm replicate (mini-swe-agent + diff submit): 1/93 instances flip between runs; 95% noise band for a single-run difference on 93 instances: ±2.2 pt.

Freehand transcript edits per instance: 0.00; exit statuses: {"done": 93}, {"done": 93}.

Model spend for these runs (OpenRouter usage): $55.00.

