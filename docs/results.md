# Results

How well Argus v2 finds hardware Trojans, compared with simpler methods. The questions, metrics and decision
rules were [registered before training](preregistration_v2.md).

## How to read the tables

- **Top-5% line recall** is the main metric: the share of Trojan lines among the 5% of lines that a model
  ranks highest. A random order gives about 5%.
- **Test sets.** S1 is a random split of the generated designs and the easiest test. S2 hides one Trojan type
  during training, S3 one generator. S4 uses Trust-Hub and GHOST, S5 clean third-party designs. S4 and S5 are
  never used for training or for choosing anything.
- **±** is the standard deviation over five seeds. Brackets are 95% bootstrap intervals over host designs.
  Trust-Hub has only four hosts, so its intervals are wide.
- **Shuffled** models are trained on wrong labels on purpose. They must do no better than a random ranking;
  if they do, something leaks.
- **Upper limit: the true Trojan lines first** is not a model. Where Trojans fill more than 5% of a design, no
  ranking can reach a Top-5% recall of 1.
- **Constant rule** learns nothing: it marks lines that compare a signal with a wide constant. A model that
  does not beat it has not learned much.

## Measured results

The rest of this page is written by `scripts/eval/update_docs.py` from `results/v2/REPORT.md`.

<!-- report:begin -->
**Interim results.** The comparison models and ablations are still in training, so the full tables and the verdicts on
the [registered hypotheses](preregistration_v2.md) are not measured yet. Finished so far, mean ± standard
deviation over five seeds:

| Model | Generated, random split: design AUROC | Trust-Hub: design AUROC | Trust-Hub: Top-5% line recall | GHOST: design AUROC | GHOST: Top-5% line recall | Clean IP flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant rule, no learning | 0.957 ± 0.013 | 0.736 ± 0.000 | 0.040 ± 0.000 | 0.714 ± 0.000 | 0.079 ± 0.000 | 0.257 ± 0.034 |
| Phase 1 features, gradient boosting | 0.935 ± 0.007 | 0.668 ± 0.092 | 0.298 ± 0.037 | 0.760 ± 0.076 | 0.432 ± 0.024 | 0.146 ± 0.066 |
| Graph network without text (`model-graph.pt`) | 0.994 ± 0.003 | 0.778 ± 0.038 | 0.254 ± 0.017 | 0.683 ± 0.016 | 0.273 ± 0.019 | 0.169 ± 0.077 |
| **Argus** (`model.pt`) | 0.994 ± 0.003 | 0.718 ± 0.038 | 0.277 ± 0.016 | 0.738 ± 0.045 | 0.343 ± 0.036 | 0.163 ± 0.095 |

Argus is close to perfect on generated Trojans of the kind it was trained on, and much weaker on real benchmarks.
There it is not shown to beat the Phase 1 features at finding Trojan lines.
<!-- report:end -->
