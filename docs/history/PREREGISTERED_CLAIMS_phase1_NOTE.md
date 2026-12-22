# Note on `PREREGISTERED_CLAIMS_phase1.md`

This note records facts about the file next to it. The file itself is kept unchanged.

- The file was added in commit `6061b1a` on 2026-10-24 11:25:43 +0530 (author Nanda Kumaran G) as
  `docs/PREREGISTERED_CLAIMS.md`, with the message "docs: pre-register decision rules for Claims C1
  and C2 prior to evaluation". It was moved to `docs/history/` in WP0.
- Evaluations had been run and committed on the same line of history before that commit:
  - `e91e955` (2026-10-23 10:45:15 +0530) added `results/lofo_results.json` and `results/REPORT.md`:
    the Phase 1 leave-one-family-out evaluation of models B0, M1–M5, including the M1-vs-M2
    control-edge ablation (M2 = M1 without control features) and the shuffled-label control.
    `f44ace2` (2026-10-23 10:48:28 +0530) is the Phase 1 checkpoint that contains these results.
  - `d0b9a51` (2026-10-23 12:41:45 +0530) re-ran the evaluation with changed labels and added
    `results/lofo_results_v2.json`.
  - `4445c0c` (2026-10-24 09:32:50 +0530) added `results/controls.json` (shuffle controls and
    baseline evaluation) and `results/label_checks.json`.
- `a9401ee` (2026-10-24 11:25:20 +0530), 23 seconds before `6061b1a`, added the feature code for the
  models the file names (`V_ctrl`, `V_noctrl`).
- `scripts/evaluate_claims.py` and `results/CLAIMS_VERDICT.md`, which the file's "Enforcement"
  section names, do not exist in any commit of any branch (checked with
  `git log --all -- '**/evaluate_claims.py' '**/CLAIMS_VERDICT.md'`).

A pre-registration for v2 will be written before WP9.
