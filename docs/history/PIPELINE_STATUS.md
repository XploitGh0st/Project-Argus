# Pipeline Status

<!-- CACHE PATHS -->
<!-- Digraphs: .cache/digraphs/ -->
<!-- Labels:    .cache/labels/ -->
<!-- Features:  .cache/features/ -->

## Phase 0 (Improvement) — Orientation & Verification ✅
- Git commit: `d0b9a517c79687084b958a7226ebe8c628e2ec01`, recorded in `results/RUN_META.json`.
- Cached paths: `.cache/digraphs/`, `.cache/labels/`, `.cache/features/`.
- Exclusions: 4 designs (AES-T400, T1600, T1700 [Bind dest empty], memctrl-T100 [DFEvalValue, no clean]) documented in `results/exclusions.json`.
- AES elaboration documented in `docs/GRAPH_BUILD_NOTES.md` (full SBox elaboration, flat case patch >32, no blackboxing).

## Phase 1 (Improvement) — Label Integrity & Control Baselines ✅
- Prefix match clean-to-infected: 100.0% across 44 usable pairs (AES, PIC16F84, RS232, wb_conmax).
- External spreadsheet validation: 100.0% trojan token recall against ground-truth labels (`results/label_checks.json`).
- Shuffle control: Mean ROC-AUC = 0.5060 across 4 families (AES: 0.5673±0.174, PIC: 0.4851±0.105, RS232: 0.5003±0.074, wb_conmax: 0.4713±0.150).
- Baselines evaluated: Random (ROC 0.50), Out-Degree, B0_rarity, T3 depth-3 tree (`results/controls.json`).
- Single-feature analysis: top 10 features per family recorded; rarity and ctrl out-degree lead PIC/wb_conmax.

## Phase 2 (Improvement) — Method Enhancements & Feature Expansion ✅
- Extracted 13 NEW guard/control-derived features in `modules/argus_ml/src/argus_ml/nodefeat_ctrl.py`.
- Features cached in `.cache/features_ctrl/<bid>/features.npz`: 0 NaNs across all 8,974,462 nodes in 44 designs.
- Column counts verified: V_ctrl = 75 features (62 baseline + 13 new guard features), V_noctrl = 56 features (all 6 ctrl features stripped).
- Score smoothing implemented: 2-iteration normalized neighbor mean with inner LOFO selection of alpha in {0.0, 0.3, 0.6}.
- Zero-leakage preserved: strictly no signal names, instance names, or node IDs used in feature matrices.



- Branch: version1-trojan-pipeline
- Modules found: verilog_ast_parser, ast_to_cfg, ast_to_dfg, dependency_digraph, argus_ml, argus_controller
- merge.py fixed: generic control_dep logic (was FSM-only). trojan_trigger.v now gives 3 control_dep edges (spec said 4; decision: 3 is correct — trojan_active is a wire traced through, not a root)
- Inventory: 62 total, 27 AES ok, 14 RS232 ok, 4 PIC16F84 ok, 2 wb_conmax ok, 1 memctrl no_clean, 14 VHDL excluded
- .gitignore updated for TrustHub/ and .cache/

## Phase 1 — Preprocessing & Build ✅
- Pyverilog patches: fast ScopeChain/ScopeLabel hashing, shallow copy, flat case >32, searchTerminal scope slice, SSA/wide reg filter in isFsmVar.
- Normalization: `include resolution, implicit net declarations, empty port dummies, timescale/trailing comma stripping.
- Audit: 91/95 runs complete (24/27 AES infected + 2 clean, 4/4 PIC16F84, 14/14 RS232, 2/2 wb_conmax). 4 failed: AES-T400, T1600, T1700 (Bind dest empty), memctrl-T100 (DFEvalValue, no clean).
- Trojan elaboration: AES-T100 elaborated 2457 trojan-only signals across TSC, lfsr, top modules.
- Unit tests: 62 tests across argus_ast, argus_cfg, argus_dfg, dependency_digraph all PASS.

## Phase 2 — WL-3 Node Labels ✅
- Implemented 3-round Weisfeiler-Lehman diffing with extra hash counts and hierarchical signal name diffing.
- Validation: clean vs itself yields 0 positives. AES-T100: 0.80% positives, 100% agreement with new signals.
- Reported high positive rate (>10%) on PIC16F84 (~47%), RS232 (~56%), wb_conmax (39-97%) due to adjacent node hash propagation (label noise).
- Labels cached for all 44 designs in .cache/labels/.

## Phase 3 — Node Features ✅
- Fixed 62-column numerical feature matrix (structural one-hot, degree, constants, comparators, rarity, SCC counter cycles, I/O BFS distances, 1-hop max/mean, percentiles).
- Vectorized implementation with zero signal name / node id leakage.
- Features cached for all 44 designs in .cache/features/.

## Phase 4 — Leave-One-Family-Out Evaluation ✅
- Executed 4 LOFO folds across AES, PIC16F84, RS232, wb_conmax (1:20 downsampling + family sample weighting).
- Models evaluated: B0, M1 (HistGradientBoosting, primary), M2 (non-ctrl ablation), M3 (PyG Typed R-GCN), M4 (Untyped GCN), M5 (Ensemble).
- M1 macro-average: ROC-AUC = 0.6925, PR-AUC = 0.6607, Recall = 93.22%, F1 = 0.5821. RS232: ROC-AUC 0.8610, F1 0.8578. PIC16F84: ROC-AUC 0.9161, Recall 100%.
- Controls: Shuffled labels yielded chance ROC-AUC (0.5537 macro); control edge ablation (M1 vs M2) confirmed.
- Results saved to results/lofo_results.json and auto-generated results/REPORT.md.

## Phase 5 — Deliverables ✅
- Trained best M1 model on all 44 labeled benchmarks; saved to models/best/model.joblib and models/best/metadata.json (threshold=0.0467).
- Implemented scripts/scan.py CLI supporting --target, --top, --format (text/json), --threshold. Smoke tested on trojan_trigger.v (14/14 trojan nodes flagged, exit code 1).
- Authored docs/PIPELINE_SUMMARY.md (headline metrics, biggest win, biggest fail, GNN vs trees analysis, next steps).
- Pipeline complete end-to-end with all deliverables verified and committed.

## Phase 6 — Label Audit & LOFO V2 (Ground-Truth & Ranking) ✅
- Audited labels: resolved WL-3 3-hop dilation, Pyverilog `_rn` counter shifts, and AES `top.AES.` wrapper prefix mismatch.
- Ground-truth baserates normalized: AES 0.104%, PIC 2.624%, RS232 6.523%, wb_conmax 0.229% (0 designs >13% positives).
- LOFO V2 evaluation (5 seeds, B=1000 design bootstrap CI): M1 macro ROC-AUC = 0.6875, M5 ensemble = 0.6996, M1_shuffled = 0.3949.
- Control ablation: Delta Macro ROC-AUC (M1 - M2) = +0.0648 (+0.1996 AES, +0.0717 PIC, +0.0548 wb_conmax, -0.0667 RS232).
- Practical inspection ranking: Top-5% node inspection retrieves 51.46% (AES) and 32.35% (PIC16F84) of all trojans with M5.
