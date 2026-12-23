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
<!-- report:end -->
