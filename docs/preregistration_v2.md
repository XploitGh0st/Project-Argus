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

**2026-12-23, after a code review and still before any v2 model was trained on real data**

4. **Near-copies of a host stay together.** The filter that should have removed near-duplicate hosts from
   the generated set was faulty. Generated hosts that share at least half of their token shingles, in either
   direction, now form one group, and splits and bootstrap treat a group as one base design.
5. **Bootstrap unit of the external sets.** Designs are resampled by host family: Trust-Hub by its four
   hosts (two versions of the AES host had counted as two), GHOST by host, clean IP by source repository.
6. **Same notation everywhere.** Constants and redundant parentheses are written in one way in clean,
   infected and external designs before a model sees the text. The inserted code had used one style that
   its hosts rarely use.
7. **A rule as a baseline.** `const-compare` marks lines that compare with a constant and scores them by its
   width. Most generated triggers contain such a comparison, so this shows how much needs no learning.
8. **Control rule.** The design score takes the highest lines, so it depends on the design's length and
   chance is not exactly 0.5. The shuffled controls are compared with `random` on the same designs instead
   of with 0.5. A control passes if the interval of the difference includes 0 or the difference is below
   0.05, for line AUROC and design AUROC on S1 to S3 and S4 Trust-Hub.
9. **Lines without a graph node.** `hgb-62`, `hgb-v2` and `rarity` score graph nodes and cannot find Trojan
   lines without one. Top-5% recall over the lines that have a node is reported in addition for all models.
   H6 is still decided on the primary metric; the report says if the other metric disagrees.
10. **Completeness.** A hypothesis is decided only when all five seeds and all folds of the models it
    compares are present.

**2026-12-24, after the choice of the embeddings on validation data, before any test result**

11. **Hashed tokens are the line embeddings.** On 200 designs of the training and validation parts, the rule
    above picks the hashing of tokens and character triples over both code language models
    (`results/embedding_choice.json`). All registered models with text use it.
12. **Added comparison.** `text-hgb` and `fusion-rgcn` are also trained on the embeddings of the better language
    model, on S2 and S4, and reported as an ablation. The result does not change which model is the main
    one, even if the language model does better on a test set.
13. **No hyperparameter search.** The first two settings of the search scored 0.99992 and 0.99986 of 1 on the
    validation designs (`results/v2/hyperparameters.json`). Such scores cannot rank settings, so the search was
    stopped and all networks use the defaults, which were the first setting. The control with shuffled labels
    was at chance on the same designs (design AUROC 0.47, line AUROC 0.49), so this is not a label leak: the
    generated Trojans are easy to recognize for a model trained on others of their kind. S1 to S3 can
    therefore show little difference between models. S4 and S5 carry the evidence.
14. **Upper limit.** `best-possible` ranks the true Trojan lines first. It is not a model. It shows the highest
    Top-5% recall that a test set allows, which is below 1 where Trojans fill more than 5% of a design.

**2026-12-24, after the external tests of the main models**

15. **A failed control, and what it means.** Argus trained on shuffled labels does not pass the check on S4 Trust-Hub:
    its line AUROC is 0.063 and its design AUROC 0.127 above the random ranking. The report keeps showing this as FAIL,
    and the rule is not changed. The search for a leak that the plan asks for found none. Networks with random
    weights that were never trained, and so never saw a label, are as far from chance on the same designs (design AUROC
    0.519, line AUROC 0.559, mean of 12; the shuffled control has 0.533 and 0.558; see
    `results/v2/untrained_control.json`). The cause is the test set: 27 of the 47 infected designs share one host, so any
    network moves them together, and the random ranking itself is at 0.406 for designs because its score grows with length.
    Results on Trust-Hub should be read against these values, not against 0.5.
