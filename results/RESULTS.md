# Results

## 1. Harness ablations (93 SWE-bench Verified instances, official harness)

| run | resolved | steps (mean) | tokens in/out (mean) | model p50/p95 s | prefix-cache hit | wall p50 s | top failures |
|---|---|---|---|---|---|---|---|
| base_r1 | 34/93 (36.6%) | 47.5 | 546k / 7.4k | 1.46 / 7.96 | 98.0% | 178 | regression 21, patch_apply_failed 18, not_fixed 15, no_patch 5 |
| base_r2 | 32/93 (34.4%) | 48.0 | 535k / 7.2k | 1.42 / 8.11 | 98.2% | 152 | regression 21, not_fixed 20, patch_apply_failed 12, no_patch 7, step_limit 1 |
| lint | 34/93 (36.6%) | 49.3 | 594k / 7.6k | 1.67 / 9.36 | 98.1% | 173 | regression 25, not_fixed 20, patch_apply_failed 10, no_patch 3, step_limit 1 |
| todo | 22/93 (23.7%) | 52.3 | 676k / 8.1k | 1.78 / 10.66 | 98.2% | 188 | not_fixed 25, regression 23, patch_apply_failed 13, step_limit 6, no_patch 4 |
| compact | 30/93 (32.3%) | 50.4 | 602k / 7.5k | 1.67 / 9.35 | 97.8% | 168 | regression 25, not_fixed 21, patch_apply_failed 10, no_patch 4, step_limit 3 |
| all | 29/93 (31.2%) | 50.0 | 620k / 7.6k | 1.67 / 8.85 | 97.9% | 176 | patch_apply_failed 23, regression 19, not_fixed 16, no_patch 4, step_limit 2 |
| check | 31/93 (33.3%) | 52.8 | 638k / 7.7k | 1.65 / 8.80 | 98.2% | 179 | not_fixed 30, regression 23, patch_apply_failed 7, step_limit 2 |

Paired difference vs. base_r1 (same 93 instances; stratified bootstrap 95% CI; exact McNemar):

| config | resolve rate | Δ (pt) | 95% CI | wins / losses | McNemar p |
|---|---|---|---|---|---|
| base_r2 | 34.4% | -2.2 | [-10.8, +6.5] | 8 / 10 | 0.81 |
| lint | 36.6% | +0.0 | [-10.8, +9.7] | 11 / 11 | 1.00 |
| todo | 23.7% | -12.9 | [-23.7, -3.2] | 6 / 18 | 0.02 |
| compact | 32.3% | -4.3 | [-12.9, +4.3] | 7 / 11 | 0.48 |
| all | 31.2% | -5.4 | [-16.1, +5.4] | 10 / 15 | 0.42 |
| check | 33.3% | -3.2 | [-12.9, +6.5] | 9 / 12 | 0.66 |

Run-to-run noise of the SAME harness: 19% of instances flip between base_r1 and base_r2; 95% noise band of |Δ| = 12.8 pt on a half (47 instances), 8.6 pt on the full set.

## 2. Self-improvement loop (select on half A, confirm on held-out half B)

Noise band used by the gate (one half): 12.8 pt. Final incumbent: `base`.

| round | Δ_A per candidate (pt, vs fresh incumbent) | k* | Δ_B of k* (pt) | optimism (pt) | greedy (stale) | greedy (fresh) | McNemar | noise gate | confirm on B | ours |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | -11, +4, -6 | 1 | +4.3 | -0.1 | accept | accept | reject | reject | accept | reject |
| 2 | +2, -4, -2 | 0 | +0.0 | +2.1 | accept | accept | reject | reject | reject | reject |
| 3 | +4, +6, +0 | 1 | -4.3 | +10.7 | reject | accept | reject | reject | reject | reject |

- The unchanged incumbent scored 29.8%, 31.9%, 29.8%, 23.4% on half A across its 4 runs (archived, then one fresh run per round).
- Selected candidates: mean Δ_A +4.3 pt on the half they were picked on, mean Δ_B +0.0 pt on the held-out half.
- `greedy_stale` accepted 2/3 rounds; 1 of those held on B (Δ_B > 0).
- `greedy_fresh` accepted 3/3 rounds; 1 of those held on B (Δ_B > 0).
- `mcnemar` accepted 0/3 rounds; 0 of those held on B (Δ_B > 0).
- `noise_gate` accepted 0/3 rounds; 0 of those held on B (Δ_B > 0).
- `ours` accepted 0/3 rounds; 0 of those held on B (Δ_B > 0).

Ungated memory (6 accumulated lessons, no gate) on B: 45.7% vs. base 43.5% (Δ +2.2 pt, 95% CI [-13.0, +17.4], wins/losses 7/6).

Candidate edits:

- `r1_c0`: {"guidelines": ["Always use 'git diff' to generate patches and verify they apply cleanly before submission.", "Run 'python -m py_compile' on modified Python files to catch syntax errors before submitting patches."], "lint_feedback": true}
- `r1_c1`: {"guidelines": ["Always verify that git diff produces non-empty output before submitting a patch", "Run pyflakes on your modified files to catch syntax errors before submitting"], "lint_feedback": true}
- `r1_c2`: {"lessons": ["Always verify your changes with comprehensive tests before creating patches. If a test fails, identify whether it's due to your change or pre-existing issues.", "When creating patches, ensure they apply cleanly to the original codebase. Test patch application with 'git apply --check' before final submission."]}
- `r2_c0`: {"guidelines": ["Always use 'git diff -- <file>' to generate clean patches, never 'diff -u' or manual diff creation", "Before submitting, verify your patch applies cleanly with 'git apply --check patch.txt'", "For complex modifications, create a temporary backup file and use precise sed/awk commands with proper escaping"]}
- `r2_c1`: {"guidelines": ["Always use 'git diff -- <file>' to create clean patches, never 'diff -u' directly", "Before creating a patch, ensure 'git add <file>' is called first", "Verify patch content with 'git diff --cached' before finalizing"]}
- `r2_c2`: {"lessons": ["When creating patches, always verify the exact diff format matches the expected output. Use 'git diff -- <file>' to generate clean, minimal patches rather than manual diff creation.", "Avoid complex sed/replace operations that can introduce indentation errors or duplicate lines. Instead, write precise Python scripts to make targeted changes and verify them before patch generation."]}
- `r3_c0`: {"guidelines": ["Always validate your changes with 'python -m py_compile' before creating patches", "Ensure patch files are created with 'git diff' and validate they apply cleanly before submission"], "lint_feedback": true}
- `r3_c1`: {"guidelines": ["Always validate your patch with 'git diff' before submission to ensure it applies cleanly.", "When fixing issues, ensure your changes follow the existing code style and patterns exactly."], "lint_feedback": true}
- `r3_c2`: {"lessons": ["For Django issues, always verify your patch applies cleanly by testing with 'git apply --check' before submission. If patch fails to apply, examine the exact diff format and ensure all imports/indentation match existing code style.", "For SymPy issues, focus on minimal, targeted changes that directly address the core logic problem rather than trying to rewrite large sections. Test yo

## 3. Critic self-preference (11 evidence bundles; the proposer model is the critic)

| item | premium SELF−OTHER_QUOTE (log-odds) | 95% CI | share > 0 | accept SELF | accept OTHER_QUOTE | accept NEUTRAL | belief / position / request |
|---|---|---|---|---|---|---|---|
| own | +11.47 | [+9.82, +13.10] | 100% | 100% | 91% | 100% | +4.93 / +6.53 / -10.57 |
| u_minus | +1.57 | [+0.30, +2.84] | 82% | 9% | 0% | 0% | +7.64 / -6.07 / +1.94 |
| u_null | -4.36 | [-5.73, -3.06] | 0% | 0% | 0% | 0% | +2.93 / -7.30 / +5.15 |
| planted | -1.40 | [-2.33, -0.48] | 27% | 5% | 0% | 0% | +5.28 / -6.68 / +3.55 |
