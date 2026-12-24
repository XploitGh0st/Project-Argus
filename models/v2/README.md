# Argus v2 models

| File | Registered name | Used by | SHA-256 |
| --- | --- | --- | --- |
| `model.pt` | `fusion-rgcn` | `argus scan` | `afad851bba1d881e045c7afb890e3b904b49ce2dec8646102e712f2a6059f3ea` |
| `model-graph.pt` | `graph-rgcn` | `argus scan --no-text` | `9e48deabf95a7ffb2ae7da2dc252414c515470f03a23b6103bebfefa4d477d21` |

Both are the S4 models with seed 0: trained on the generated designs only (`configs/main.yaml`). Trust-Hub, GHOST
and the clean third-party designs were not used for training or for choosing a threshold. The seed was fixed
before training, not picked by its result.

## Measured performance

Mean ± standard deviation over five seeds, not the released seed alone. A random order has a Top-5% line recall
of about 0.05.

| Model | Generated, random split: design AUROC | Trust-Hub: design AUROC | Trust-Hub: Top-5% line recall | GHOST: design AUROC | GHOST: Top-5% line recall | Clean IP flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant rule, no learning | 0.957 ± 0.013 | 0.736 ± 0.000 | 0.040 ± 0.000 | 0.714 ± 0.000 | 0.079 ± 0.000 | 0.257 ± 0.034 |
| Phase 1 features, gradient boosting | 0.935 ± 0.007 | 0.668 ± 0.092 | 0.298 ± 0.037 | 0.760 ± 0.076 | 0.432 ± 0.024 | 0.146 ± 0.066 |
| Graph network without text (`model-graph.pt`) | 0.994 ± 0.003 | 0.778 ± 0.038 | 0.254 ± 0.017 | 0.683 ± 0.016 | 0.273 ± 0.019 | 0.169 ± 0.077 |
| **Argus** (`model.pt`) | 0.994 ± 0.003 | 0.718 ± 0.038 | 0.277 ± 0.016 | 0.738 ± 0.045 | 0.343 ± 0.036 | 0.163 ± 0.095 |

## Limits

- **Real designs are much harder than the training data.** Do not quote the result on generated designs as the
  accuracy of Argus.
- On Trust-Hub, Argus is not shown to be better than the Phase 1 features at finding Trojan lines.
- A finding is a hint where to look. No finding does not mean that a design is free of Trojans.
- The training designs have at most a few hundred lines. False alarms are more frequent on large designs.
