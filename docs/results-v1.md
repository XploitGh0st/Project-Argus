# Phase 1 results (v1)

**These numbers are historical. They do not describe how well Argus finds Trojans, and they must not be
quoted as its performance.** They were measured against labels that are partly wrong, with a feature bug
and an unsuitable decision threshold, and they cannot be reproduced exactly from committed code. Work
package WP3 replaces them. This page says what was measured and what is wrong with it.

Sources: [`results/v1/lofo_results.json`](../results/v1/lofo_results.json) and
[`results/v1/REPORT.md`](../results/v1/REPORT.md) for the Phase 1 run (commit `f44ace2`),
[`results/v1_reproduction.json`](../results/v1_reproduction.json) and
[`results/v1_reproduction_shared_nodes.json`](../results/v1_reproduction_shared_nodes.json) for the
re-runs, and [`CHANGELOG.md`](../CHANGELOG.md) for the analysis. `REPORT.md` is kept as it was generated;
where it disagrees with this page, this page is right.

## What was measured

- **Task:** score every node of a design's dependency graph as Trojan or not. The metrics are per node.
  They say nothing about source lines or about whole designs.
- **Data:** 44 infected Trust-Hub designs: 24 AES, 4 PIC16F84, 14 RS232 and 2 wb_conmax. The clean
  designs were used only to make the labels, so false alarms on clean designs were not measured.
- **Split:** leave one family out. Train on three families, test on the fourth, four times.
- **Labels:** a node is positive if its 3-round Weisfeiler-Lehman (WL-3) hash changed between the clean
  and the infected graph.
- **Runs:** one, with seed 42. There are no confidence intervals.

### Models

| Name | What the code implements |
| --- | --- |
| B0 | Decision tree, depth 3 |
| M1 | `HistGradientBoostingClassifier` on 62 engineered node features |
| M2 | M1 without the control-dependency features |
| M3 | R-GCN: two `RGCNConv` layers, hidden size 32, three edge types |
| M4 | The same R-GCN with one edge type (`REPORT.md` calls it an untyped GCN) |
| M5 | Mean of the M1 and M3 scores |
| M1_shuffled | M1 trained on shuffled labels, as a control |

### Historical numbers

Macro average over the four families:

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.6155 | 0.5154 | 0.4834 | 0.9309 | 0.5574 |
| M1 | 0.6925 | 0.6607 | 0.5044 | 0.9322 | 0.5821 |
| M2 | 0.7008 | 0.6623 | 0.5201 | 0.8893 | 0.5685 |
| M3 | 0.6642 | 0.5951 | 0.4447 | 0.8341 | 0.5183 |
| M4 | 0.6700 | 0.5850 | 0.4382 | 0.8319 | 0.5191 |
| M5 | 0.6658 | 0.6318 | 0.4744 | 0.9710 | 0.5793 |
| M1_shuffled | 0.5537 | 0.5365 | 0.4601 | 1.0000 | 0.5712 |

ROC-AUC per held-out family:

| Model | AES | PIC16F84 | RS232 | wb_conmax |
| --- | ---: | ---: | ---: | ---: |
| B0 | 0.6147 | 0.4988 | 0.7631 | 0.5852 |
| M1 | 0.3924 | 0.9161 | 0.8610 | 0.6005 |
| M2 | 0.4091 | 0.9031 | 0.8568 | 0.6344 |
| M3 | 0.6631 | 0.7248 | 0.8447 | 0.4240 |
| M4 | 0.6615 | 0.6923 | 0.8387 | 0.4875 |
| M5 | 0.5246 | 0.8116 | 0.8765 | 0.4506 |
| M1_shuffled | 0.6238 | 0.6376 | 0.5739 | 0.3794 |

## Known problems

F1, F5, F6 and F10 are the finding numbers of the project's implementation plan.

### F1: the labels are noisy

A WL-3 hash changes when anything within three hops of a node changes, so host logic next to a Trojan is
labelled as Trojan. In the small designs this marks a large part of the host:

| Family | Nodes | Labelled positive |
| --- | ---: | ---: |
| AES | 8,830,969 | 113,043 |
| PIC16F84 | 13,795 | 6,678 |
| RS232 | 9,827 | 6,518 |
| wb_conmax | 119,871 | 81,524 |

Every metric above is measured against these labels, and every model was trained on them. A high score
means agreement with the labels, not detection of Trojan logic. The high PR-AUC and precision in the
small families also follow in part from the high share of positives.

### AES labels: every infected signal counts as Trojan

The labeller compares full signal names. The clean AES designs have the top module `aes_128` and the
infected ones have `top`, so the same signal is `aes_128.*` in one and `top.AES.*` in the other, and none
of them match. In AES-T100 all 2654 infected signal nodes are labelled positive, although 2638 of them
exist in the clean design under the other prefix.

### F5: the AES result is inverted

M1 has a ROC-AUC of 0.3924 on AES, which is worse than random ranking and below the shuffled-label
control (0.6238). Wrong labels are the suspected cause; this is not confirmed. AES has 8,830,969 of the
8,974,462 test nodes, so the micro-pooled table in `REPORT.md` is almost entirely an AES result.

### F6: model names did not match the code

Phase 1 documents described the detector as a graph neural network. The main model, M1, is gradient
boosting on engineered features, and it is the model behind `argus scan`. The only graph neural networks
that were evaluated are the small ones listed as M3 and M4. The larger GNN code from an earlier stage was
never evaluated here, and WP0 removed it.

### F10: signal types were lost in the features

The graph stores a signal's type as a list, for example `["Input"]`. The feature code turns the list into
the text `"['Input']"`, which matches none of the known types. As a result:

- every signal falls into the `termtype_other` column, and the other seven signal-type columns are always 0;
- no primary input or output is recognised, so `dist_from_input` and `dist_to_output` have the value 99
  for every node.

Nine of the 62 features therefore carry no information. The bug is kept in `argus.features.legacy`,
because the stored model depends on it. The effect of fixing it is not measured yet.

### The threshold makes precision, recall and F1 unusable

In each fold one threshold was chosen, from M1's scores on its own training data, and then applied to
**all** models. Precision, recall and F1 therefore cannot be used to compare models. The shuffled control
shows the effect: it flags every node (recall 1.0000) and still gets an F1 of 0.5712, against 0.5821 for M1.
The scan has the same weakness: on the 14-node example `tests/fixtures/verilog/trojan_trigger.v` it flags
all 14 nodes.

### The controls do not show what the report says

`REPORT.md` says the shuffled control confirms that there is no leakage. It was one shuffle per fold, and
its ROC-AUC ranges from 0.3794 to 0.6376 across families, so it does not support that statement.
`REPORT.md` also gives −0.0083 as the change from removing the control-dependency features. That value is
M1 minus M2, so M2, without those features, scored slightly higher. The sign changed in the re-run (below).
Phase 1 is no evidence that control-dependency features help.

### The run cannot be reproduced exactly

The target was agreement within ±0.005. Running `make reproduce-v1` on 2026-12-22 gave the same 44 designs
and the same four failed builds, but different metrics:

| | Within ±0.005, full re-run | Within ±0.005, shared nodes only |
| --- | ---: | ---: |
| Family metrics (PIC16F84, RS232, wb_conmax) | 37 of 105 | 76 of 105 |
| Family metrics (AES) | 22 of 35 | 27 of 35 |
| Macro averages | 10 of 36 | 25 of 36 |

Macro ROC-AUC in each run:

| Model | Phase 1 | Full re-run | Shared nodes only |
| --- | ---: | ---: | ---: |
| B0 | 0.6155 | 0.6154 | 0.6155 |
| M1 | 0.6925 | 0.6923 | 0.6902 |
| M2 | 0.7008 | 0.6869 | 0.6906 |
| M3 | 0.6642 | 0.7129 | 0.6649 |
| M4 | 0.6700 | 0.6768 | 0.6685 |
| M5 | 0.6658 | 0.6953 | 0.6622 |
| M1_shuffled | 0.5537 | 0.4582 | 0.5323 |

The M1 − M2 difference went from −0.0083 to +0.0054 in the full re-run and −0.0004 with shared nodes only.

The cause is that most Phase 1 graphs came from a cache built by code that is in no commit. The committed
Phase 1 preprocessor declares some wires that it should not, which adds isolated nodes to 45 of the 54 AES builds
and all 4 wb_conmax builds. The WL labeller marks these extra nodes as Trojan. "Shared nodes only" is a
second run with the extra nodes removed. It is closer to Phase 1 but still does not match. The code from
before the WP0 restructure builds the same graphs as the code after it (checked on AES-T100), so the
restructure is not the cause. `CHANGELOG.md` has the full analysis.

## Why WP3 replaces these numbers

WP2 replaces the WL labels with labels taken from source differences: a node is positive only if its
source line was added or changed in the infected design. WP3 then evaluates the same models again and
reports both kinds of labels side by side. It also adds:

- five seeds, with mean and standard deviation;
- metrics per design and per source line;
- macro averages over designs, with AES in its own table.

| Measurement | Status |
| --- | --- |
| Phase 1 models with source-difference labels | not measured yet |
| Whether the AES inversion goes away with correct labels | not measured yet |
| Design-level and line-level metrics | not measured yet |
| Variation across seeds | not measured yet |
| False alarms on clean designs | not measured yet |

## Later result files

`results/lofo_results_v2.json` and `results/RESEARCH_PUBLICATION_METRICS.md` come from a run after Phase 1
with a different labeller, `argus.labels.source_diff`. Despite its name, that labeller compares signal
names in the graphs, not source lines. These files are not the Phase 1 baseline, `make reproduce-v1` does
not check them, and they are not a replacement for WP3.
