# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Every number in this file comes from a run
recorded in the repository or from a results file produced by a script in the repository.

## [Unreleased]

### WP9: evaluation harness

#### Added
- `argus.exp` and `argus exp run|report|relabel|llm|formal`: splits S1 to S5 with a leakage check,
  design and line metrics with bootstrap intervals over base designs, a resumable runner, and a
  report whose tables and hypothesis verdicts are computed from the run files.
- `argus.detect`: the scan with the v2 network, from files to ranked lines.
- `mkdocs.yml` and workflows for the documentation site and for releases.
- `const-compare`, a hand-written rule as a baseline, and an automatic check of the models trained on
  shuffled labels.
- `models/v2/`: the trained networks that `argus scan` uses, with a model card.
- `results/v2/runs/`: one record per finished run (scores and metrics, no RTL). All main models are complete, the
  ablations are not.
- `results/v2/REPORT.md`, `matrix.csv`, `matrix.json` and two figures: results of the main models. The ablations, the
  language-model baseline and the formal stage are not measured yet.
- `scripts/eval/untrained_control.py`: how far from chance untrained networks are on Trust-Hub. It explains why the
  shuffled-label control fails there; the report still shows the control as failed.
- `results/v1_relabeled/`: Phase 1 models with exact labels (E1) on collapsed graphs. Uncollapsed graphs are not
  measured yet.
- `notebooks/colab/02_train.ipynb`, and `tests/test_readme.py`, which runs every command of the README.

#### Changed
- `argus scan` uses the v2 network by default. `--engine v1` gives the Phase 1 model and its output. The
  tests that pin Phase 1 output now pass `--engine v1`; their expected output did not change.
- `argus scan` exits with 2 for every error, never with 1, which means "suspicious". It reads the headers of
  a folder and reports includes that it did not find.

#### Known issues
- Phase 1 features depend on the processor. `pct_in_deg`, `pct_out_deg` and `pct_rarity_up_ctrl` rank tied nodes in
  the order of an unstable sort, which differs between x86 and ARM. `argus scan --engine v1` therefore gives other
  node scores on an ARM Mac, and `test_scan_matches_pre_restructure_golden` is skipped there; the Phase 1 code and
  its expected output stay as they are. The checks on GitHub run on Windows and Linux only for now. The baselines
  `hgb-62` and `rgcn-62` use the same columns; all their runs were made on one computer. The v2 features give ties
  equal ranks and are not affected.

#### Fixed (review before training; the evaluation changes are amendments to the pre-registration)
- Near-copies of a host stay in one part of a split and count as one design in the bootstrap. External
  designs are resampled by host family.
- Runs on different data are not compared, and a run is repeated when any setting, label or model version
  changed. A hypothesis is decided only when all seeds and folds are there.
- The network computes its line scores in full precision; in half precision many lines were tied.
- The formal stage could call a condition unreachable without a proof: start values acted as constraints,
  only one branch of `cond ? x : y` was checked, and `z`, ROMs and long condition lists were mishandled. Such
  cases now give the right status or `unknown`. No Trust-Hub result changed. The test fixture
  `registered.v` has one line split in two, because its old form expected this fault.
- Generated designs: one spelling of constants and parentheses for clean, infected and external code,
  inserted code is placed next to code of its kind, and the near-duplicate filter works. The clean hosts were
  chosen with the faulty filter, so the evaluation groups near-copies.
- Canonical external designs marked some unchanged lines as Trojan lines.
- Part selects of signals whose range does not start at 0 no longer break the rarity features.

### WP7: fusion network

#### Added
- `argus.ml`: line nodes joined with the graph, relational layers (R-GCN with basis decomposition, and
  typed attention in the style of HGT), focal loss, temperature scaling, checkpoints, and the
  baselines (gradient boosting on nodes or lines, rarity ranking, random ranking).

#### Deviations
- Every code line has its own node in the network, so lines without logic also get a score. The plan
  only scored graph nodes.
- The layers are plain PyTorch, not PyTorch Geometric, so scanning needs one dependency less.

### WP6: line embeddings

#### Added
- `argus.text.normalize`: one output line per code line, without comments, names or strings, so no
  model can read a name such as `Trojan_Trigger`.
- `argus.text.embed` and `argus text embed`: one vector per line from a code language model
  (2048-token windows with an overlap of 256), stored once per design.
- `scripts/eval/embedding_choice.py` and `notebooks/colab/01_embed.ipynb`.

#### Deviations
- The line embeddings are hashed tokens, not a code language model: on validation designs they gave the best
  line PR-AUC of the three candidates (`results/embedding_choice.json`). A model with the embeddings of the
  better language model is trained as a comparison.
- No 7B Verilog model with a clear licence and a ready 4-bit file was found, so the second candidate
  is `henil08/verilog-coder-1.5b`. `CodeV-QW-7B` is configured but untested.

### External test sets (WP9)

#### Added
- `argus.external` and `argus external fetch|build|overlap`: Trust-Hub (47 infected, 5 clean), GHOST
  (14 infected, 3 clean) and 70 clean third-party designs as test sets, with pinned sources and
  checksums. All 139 graphs build (`results/external/build.json`). The clean designs were chosen
  among those Argus can parse, so this is not a parse rate.
- `argus external overlap` lists generated host designs that also occur in a test set.

#### Changed
- `load_sources` resolves includes from the given files before it looks on disk.

#### Known limitations
- SystemVerilog and several Verilog constructs (`reg a = 0, b;`, ANSI function arguments,
  `localparam` in a parameter list) are not supported, so some known cores are missing from the
  clean set (picorv32, serv, OpenTitan).

### WP4: generated Trojan dataset

#### Added
- `argus.datagen` and `argus dataset corpus|generate|build`: clean host designs from public Verilog,
  Trojan insertion by a local language model, and a gate that accepts a design only if it compiles,
  behaves like its host until the trigger fires, changes behaviour afterwards and has a trigger that
  can be reached. Accepted designs are renamed and reformatted together with their hosts.

### WP8: formal confirmation

#### Added
- `argus.formal` and `argus formal check|doctor`: can the condition at a source line occur? Each
  condition gets one of four results: reachable from reset (with a waveform), reachable under
  abstraction (registers free), unreachable, unknown. Uses native Yosys and a solver when present
  and the YoWASP packages of the `[formal]` extra otherwise.
- `results/formal_trusthub.json` (`scripts/eval/formal_trusthub.py`): of 44 Trust-Hub triggers, 23
  are reachable from reset within 30 cycles, 20 under abstraction and 1 is unreachable
  (RS232-T400: it compares a one-bit result with 8'h4C, so the Trojan can never fire).
- `results/formal_replay.json` (`scripts/eval/formal_replay.py`): all 23 waveforms reach the
  trigger in the same cycle in Icarus Verilog when registers start at 0; 19 do with unknown (`x`)
  start values.

#### Changed
- `[formal]` no longer lists `yowasp-sby`: it is not on PyPI, and `yowasp-yosys` ships the command.

#### Deviations
- `yosys-smtbmc` is called directly instead of through `sby`, so one elaboration serves many
  conditions. `--keep-dir` writes a `job.sby` that SymbiYosys accepts.
- The payload check (a stretch goal) is not implemented.

### WP5: graph v2

#### Added
- `argus.graph.pdg`: control dependence from a statement-level control-flow graph and
  post-dominators (`control_dep`). The Phase 1 rule is kept as `control_dep_v1` for ablations.
- `argus.graph.fsm_structural`: state registers and counters found by structure, not by name, and
  `fsm_trans` edges.
- `argus.features.rarity` (probability of each condition), `argus.features.structural` and
  `argus.features.v2.node_matrix` (96 columns). `legacy_matrix` gives the 62 Phase 1 columns.
- `results/hop_count.json` (`scripts/eval/hop_count.py`): distance from the trigger to the nearest
  payload target in 39 Trust-Hub pairs: median 9 without control edges, 7 with `control_dep_v1`, 4
  with `control_dep`. A descriptive study; the target definition was changed once after a first run.

#### Changed
- Digraph 2.0 documents contain the new edge kinds, and `GRAPH_VERSION` is 7. The golden files of
  `trojan_trigger` and `fsm_traffic_light` were regenerated for them. A branch on a bare signal
  now has the line of its `if`, and register edges no longer depend on the clock's name.
- `results/labels_summary.json` was rerun: 1631 of 2646 Trojan lines carry a node (1629 before).
- pyverilog's parser tables are computed once per process, so parsing a small design takes
  milliseconds instead of 0.7 s.

#### Known limitations
- pyverilog leaves some branches out of the data flow, and they get no control edge: 83 of 1,212
  in 7 designs checked, all in memctrl-T100.
- Rarity is exact only for independent inputs. A `?:` nested in an expression gave a wrong value
  in 37 of 1,200 random conditions that were marked exact.

### WP2: exact labels

#### Added
- `argus.labels.diff` and `argus label diff`: Trojan lines from the source diff of the clean and
  the infected design, and their graph nodes. Reviewed exceptions for single Trust-Hub designs
  are in `data/trusthub/label_overrides.json`.
- `results/labels_summary.json` (`scripts/eval/label_summary.py`): over 47 Trust-Hub pairs, 1.69%
  of all nodes are Trojan nodes with exact labels and 26.77% with the Phase 1 WL-3 labels. A
  clean design compared with itself has no Trojan line and no positive node in any pair.
- `docs/label_audit.md`: labels of 10 designs compared with the Trust-Hub descriptions. The
  audit was done by an AI assistant; a human still has to sign it off.

#### Known limitations
- 1631 of the 2646 Trojan lines carry a graph node; the others are lines such as `end`, `else`
  and `begin`. A ranking of graph nodes alone cannot reach them.

### WP1: source provenance

#### Added
- `argus.frontend.parse_sources`: the v2 front end. `load_sources` expands `include` line by
  line and records a `LineMap`; `normalize_text` rewrites what pyverilog cannot parse without
  changing the line count (asserted). AST artifacts are schema 1.1 (1.0 still loads).
- `argus._pyverilog.provenance`: source lines on pyverilog's dataflow objects. It also fixes two
  pyverilog crashes (`insertCond` was never defined; system calls inside reordered trees).
- `argus.graph.digraph`: digraph schema 2.0 with `file`, `line`, `module` and `width` on nodes,
  `data` / `cond` / `register` edge kinds, sorted edges (independent of `PYTHONHASHSEED`),
  constant lookup tables as one `lut` node, and a reader for 1.0 documents.
- `argus graph coverage` (`results/wp1/line_coverage.json`): 95 of 95 Trust-Hub builds succeed
  (Phase 1: 91 of 95); 99.9968% of operator, branch and table nodes have a line, 99.9250% in
  the worst design.
- `argus.cache` (content-addressed), `argus.trusthub`, `argus.dataset` (shared sample format).

#### Changed
- `argus graph build` writes digraph 2.0; `--schema 1.0` gives the Phase 1 graph. The test that
  pins the Phase 1 output now passes `--schema 1.0`; its golden file is unchanged.
- Dummy wires for open ports are named after the instance and port position, and implicit nets
  are declared only for undeclared nets. The Phase 1 pass also declared instance names and
  named ports (see WP0, known issues); it is kept unchanged for `make reproduce-v1`.
- The provenance patches make the Phase 1 graph pipeline 3.4% slower in total over four
  designs, 7.6% on the slowest, AES-T100 (`results/wp1/provenance_overhead.json`; limit 10%).

### WP0: open-source restructure

#### Added
- `argus data verify` / `argus data checksums`, `data/trusthub/SHA256SUMS` (546 files) and
  `data/trusthub/README.md`. Trust-Hub files are read from `data/trusthub/raw/` (gitignored).
- `Makefile` (`setup`, `test`, `test-all`, `lint`, `format`, `golden`, `reproduce-v1`),
  `.pre-commit-config.yaml` (ruff lint and format, end-of-file, trailing whitespace).
- `scripts/reproduce_v1.py` (`make reproduce-v1`) and `scripts/reproduce_v1_shared_nodes.py`;
  results in `results/v1_reproduction.json` and `results/v1_reproduction_shared_nodes.json`.
- `docs/history/branch-cleanup.md`: branch list and the proposed archive tags and deletions
  for WP0 Step D (nothing done on the remote).

#### Changed
- The five `modules/*` packages are one installable package, `argus` (`src/argus/`), with
  one `pyproject.toml` (extras `[ml]`, `[text]`, `[formal]`, `[dev]`) and the `argus` command
  (`parse`, `graph build|dfg|fsm|merge`, `scan`, `data verify|checksums`). Files were moved
  with `git mv`; see `docs/schemas.md` for the old-to-new module names.
- pyverilog patches are applied by `argus._pyverilog.ensure_patched()` at the start of
  parsing and analysis, not at import time.
- Phase 1 scripts live in `scripts/v1/` (imports and paths changed only, plus the two
  changes listed under *Fixed*); results in `results/v1/`; the Phase 1 model in
  `models/v1-hgb/`; the Trust-Hub manifest in `data/trusthub/manifest.json` (POSIX paths).
- `[ml]` pins `scikit-learn==1.9.1` (the version `models/v1-hgb/model.joblib` was saved
  with), `torch==2.8.0` and `torch_geometric==2.7.0`. Phase 1 did not record its torch and
  torch_geometric versions.
- ruff (pinned 0.16.10) is clean on the whole tree except `scripts/v1/` and `docs/history/`,
  which are excluded so the Phase 1 scripts and documents stay as they were; type hints are
  required in `src/`. The lint fixes changed no behaviour (AST diff, tests, identical scan
  output on RS232-T100, PIC16F84-T100 and wb_conmax-T200). They touched
  `argus/labels/wl.py`, which is therefore no longer byte-identical to `f44ace2`'s
  `labeling.py` (an unused import, the `Sequence` import, `zip(..., strict=False)`).
- CI runs again: lint, tests on Linux/macOS/Windows with Python 3.10–3.12, and a
  non-blocking mypy job, with `PYTHONHASHSEED=0`. The old workflow skipped every job.
- `docs/PREREGISTERED_CLAIMS.md` moved unchanged to
  `docs/history/PREREGISTERED_CLAIMS_phase1.md`. It was committed (`6061b1a`, 2026-10-24)
  after the Phase 1 evaluations had been run and committed (`e91e955`/`f44ace2` with the
  M1-vs-M2 ablation, `d0b9a51`, `4445c0c`), and the `scripts/evaluate_claims.py` and
  `results/CLAIMS_VERDICT.md` it names never existed; see
  `docs/history/PREREGISTERED_CLAIMS_phase1_NOTE.md`. A v2 pre-registration will be written
  before WP9.

#### Fixed
- `results/v1/lofo_results.json` is again the Phase 1 run of commit `f44ace2` (WL-3
  labels). On `version1-trojan-pipeline` it had been overwritten by a later run with
  different labels; `scripts/v1/evaluate_lofo_v2.py` now writes only
  `results/lofo_results_v2.json`.
- `argus.labels.wl` is the Phase 1 WL-3 labeller of `f44ace2`. The structural labeller that
  replaced it after Phase 1 is `argus.labels.source_diff`.

#### Removed
- Unused HW2VEC-era code (`argus_ml.models`, `trainers`, `profiling`, `metrics`), the
  broken `argus_controller`, IDE files, the per-module `pyproject.toml` files and
  `requirements.txt`.

#### Known issues
- **`make reproduce-v1` does not reproduce `results/v1/lofo_results.json` within ±0.005.**
  Run of 2026-12-22 (Windows, Python 3.12.10, scikit-learn 1.9.1, torch 2.8.0+cpu,
  `PYTHONHASHSEED=0`), from an empty cache, compared by `scripts/reproduce_v1.py`:
  - Design set: identical (44 designs: AES 24, PIC16F84 4, RS232 14, wb_conmax 2); the same
    4 builds fail as in Phase 1 (AES-T400, AES-T1600, AES-T1700 infected; memctrl-T100).
  - Strict check (per-family metrics of every model, PIC16F84, RS232, wb_conmax): 37 of 105
    within ±0.005. B0 is within ±0.005 everywhere; M1–M5 and the shuffled-label control are
    not.
  - AES (reported, not gating): 22 of 35 within ±0.005; M1 ROC-AUC 0.3924 → 0.3846.
  - Macro averages: 10 of 36 within ±0.005; M1 ROC-AUC 0.6925 → 0.6923; the M1−M2
    ablation delta changes sign, −0.0083 → +0.0054.
  - `evaluate_lofo.py` is deterministic: a second run on the same cache gave a
    byte-identical result.
  - Record: `results/v1_reproduction.json`. Its `git_commit` field (`bb40fc8`) is the commit
    at the end of the run; the run started at `bbe7ed7`, and `src/`, `scripts/v1/`,
    `pyproject.toml` and the manifest are identical in both. The verdict in it was
    recomputed with the per-family rule (`--rejudge`).
- **Cause: the Phase 1 graphs were built by code that is in no commit.** `results/v1/audit.json`
  marks 88 of the 95 Phase 1 builds `cached`; most of that cache (e.g. AES-T100, written at
  09:52 on 2026-10-23) predates `_add_implicit_wires` (in `argus.frontend.preprocess`), which
  was first committed in `ec2a32e` at 10:15. The
  committed preprocessor declares wires it should not, in two ways:
  - every instance after the first in a multi-instance statement
    (`table_lookup t0 (...), t1 (...);` declares `wire t1;`): 29 declarations (26 distinct
    names) in AES, which elaborate to 197 isolated signal nodes per AES design;
  - a named port connected to a concatenation (`.req(	{ ... })` declares `wire req;`): 1
    name in wb_conmax, 16 isolated nodes per design.
  45 of the 54 AES builds and all 4 wb_conmax builds have these extra nodes now but not in
  Phase 1 (edges and `control_dep` counts are identical). Because their IDs differ between
  the clean and infected builds, the WL labeller labels every one as Trojan (AES-T100:
  3127 positives instead of 2930). The extra nodes also shift seven rarity and percentile
  features of every other node in those graphs, and, because each LOFO fold trains on the
  other families, they change the models tested on PIC16F84 and RS232 too. The pre-WP0
  code at `f44ace2` builds the same graphs as the current code (checked on AES-T100), so
  the restructure is not the cause. The Phase 1 code was not recreated.
- **"Shared nodes only" re-run** (`scripts/reproduce_v1_shared_nodes.py`: the unchanged
  `evaluate_lofo.py` with the extra nodes removed from the 20 affected benchmarks; node and
  positive counts then match `results/v1` for all 44): strict check 76 of 105 within
  ±0.005; AES 27 of 35 (M1 ROC-AUC 0.3853); macro 25 of 36 (M1 ROC-AUC 0.6902, ablation
  delta −0.0004). The remaining differences are mostly in M1, M2, M5 and the shuffled
  control; M3 and M4 fail 2 of their 40 family metrics. The shifted rarity and percentile
  features are not undone by removing nodes. Record:
  `results/v1_reproduction_shared_nodes.json`.
- **Phase 1 WL labels mark every AES infected signal as Trojan.** The labeller compares full
  signal IDs, but the clean AES designs have top module `aes_128` and the infected ones
  `top` (IDs `aes_128.*` vs `top.AES.*`). In AES-T100 all 2654 infected signal nodes are
  labelled positive although 2638 of them exist in the clean design under the other prefix.
  This affects `results/v1` (historical) and is for WP2 (exact labels from source diffs).
- `argus.graph.merge_v1` adds `control_dep` edges while iterating over Python sets, so
  their order in a digraph depends on `PYTHONHASHSEED` (also before WP0). Scan predictions
  were identical for seeds 0–7 on the fixture, RS232-T100, PIC16F84-T100, wb_conmax-T200
  and AES-T100, and WL-3 labels were identical for seeds 0 and 1 on RS232-T100 and
  AES-T100 although the edge order differed. `make reproduce-v1` and CI set
  `PYTHONHASHSEED=0`. Sorting the edges is planned for WP1.
- Plain `pip install -e ".[dev]"` installs scikit-learn 1.10.0, which loads the 1.9.1
  model with `InconsistentVersionWarning`s; `[ml]` pins 1.9.1.
- Not checked: `make` was not run (not installed on the development machine; every recipe
  was run by hand) and CI has not run (nothing pushed).
