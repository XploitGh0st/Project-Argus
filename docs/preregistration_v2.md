# Pre-registration of the v2 evaluation

Written before any v2 model was trained on real data and before any v2 test result existed. The
commit that adds this file is the time stamp. Later changes go into the section
[Amendments](#amendments) at the end, with the reason; the text above it stays as it is.

## What is evaluated

**Argus** in the claims below is one model: `fusion-rgcn` (graph 2.0 with v2 `control_dep`, rarity v2,
structural features and line embeddings; three R-GCN layers). `fusion-hgt` and `fusion-hgb` are
reported as alternatives. They do not replace Argus in the claims if they score better.

| Split | Training | Test |
| --- | --- | --- |
| S1 | generated designs | generated designs of unseen base circuits |
| S2 | generated designs without one Trojan type | that type, on unseen base circuits (4 folds) |
| S3 | Trojans of one LLM | Trojans of the other LLM, on unseen base circuits (2 folds) |
| S4 | all generated designs | Trust-Hub and GHOST, reported separately |
| S5 | the S4 models | clean third-party IP |

No base design is in two parts of a split, and Trust-Hub, GHOST and the clean IP are never used for
training or tuning. Seeds: 0 to 4. The seed sets both the partition and the initialization.

**Primary metric:** Top-5% line recall (share of a design's Trojan lines among its 5% most suspicious
lines, averaged over Trojan designs). **Secondary metric:** design AUROC. Every other metric is
descriptive.

## Hypotheses and decision rules

Differences are paired over the same test designs, seeds and folds. Intervals are 95% percentile
bootstrap intervals over base designs (2000 resamples).

| ID | Claim | Supported if |
| --- | --- | --- |
| H1 | Fusion localizes better than text only (`text-net`) and graph only (`graph-rgcn`) | on S2, S3 and S4 Trust-Hub, the interval of each difference in the primary metric is above 0. If this holds only on some splits, the claim is limited to them |
| H2 | v2 `control_dep` edges help | on S2, the interval of Argus minus `no-cdep` is above 0 |
| H3 | Rarity v2 helps | on S2, the interval of Argus minus `no-rarity` is above 0 |
| H4 | Formal checks remove false alerts and keep true triggers | among the top 10 alerts, at least one false alert is removed on average per design, and at least 95% of the alerts on true Trojan lines survive |
| H5 | A random split overstates performance | the primary metric of Argus on S1 is above its value on S2, S3 and S4 Trust-Hub |
| H6 | Argus beats the retrained Phase 1 model (`hgb-62`) | on S3 and S4 Trust-Hub, the interval of the difference in the primary metric is above 0 |

The false-positive rate on S5 and the detection of GHOST Trojans are reported without a threshold for
success.

## Choices made on validation data only

- **Embedding model:** the candidate with the best line PR-AUC of the text-only gradient-boosting
  baseline on a validation subset of generated designs. If two are within 0.01, the smaller one.
- **Hyperparameters of the networks** (hidden size, layers, learning rate, dropout, focal alpha): a small
  search on the validation part of S1, seed 0. The same values are then used for all networks, splits
  and seeds.
- **Early stopping:** mean of line PR-AUC and design AUROC on validation designs.
- **Design threshold** for accuracy, F1 and false-positive rate: best F1 on validation designs.
- **Design score:** mean of the five highest line scores. Not tuned.

## Exclusions

A design is left out only if the front end cannot build its graph. These designs are listed with the
error in `results/external/build.json` and `results/dataset/gate.json`. No design is removed because of
its result.

## Controls

- `random`: chance level of every metric.
- `/shuffled`: Argus and `hgb-62` trained on permuted labels. Their line AUROC and design AUROC must be
  close to 0.5; otherwise the evaluation leaks and no result is reported until the leak is found.

## Reporting

All models, splits and metrics that were run are reported, including negative results. Trust-Hub has
few host circuits (its benchmarks are variants of four), so its intervals over base designs are wide
and its results do not show generalization to new hosts.

## Amendments

**2026-12-23, before any v2 model was trained on real data**

1. **Training hosts removed.** Generated host designs that also occur in Trust-Hub, GHOST or the clean IP
   (at least half of the token shingles shared in either direction, names ignored) are left out of every
   split. Reason: some clean IP is also in the public corpus the hosts come from.
2. **Form of the external designs.** S4 and S5 use the published files as they are. The same designs,
   renamed and reformatted like the generated ones, are reported in addition and do not enter any
   hypothesis. Reason: a difference between the two shows how much the source style matters.
3. **H4 test set.** The alerts are those of Argus with seed 0 on infected designs of S1 and S4, all
   datasets pooled. Reason: the original text did not name the designs.
