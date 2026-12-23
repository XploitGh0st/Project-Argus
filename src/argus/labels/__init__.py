"""Labels for training and evaluation.

* :mod:`argus.labels.diff` - exact Trojan lines from the source diff of a clean and an infected
  design, and their projection onto graph nodes. Used for everything in v2.
* :mod:`argus.labels.wl` - the Phase 1 WL-3 graph-diff labeler (``argus_ml.labeling`` at
  commit f44ace2, restored unchanged). Used by ``scripts/v1`` to reproduce Phase 1.
* :mod:`argus.labels.source_diff` - the structural graph-diff labeler that replaced it on
  ``version1-trojan-pipeline`` after Phase 1 (commit d0b9a51).
"""
