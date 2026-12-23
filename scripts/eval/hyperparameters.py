"""Choose the hyperparameters of the networks on validation data (see the pre-registration).

Random search on the training and validation parts of S1, seed 0; the test part is never loaded
into a model. Every configuration is trained once, the best few are repeated with more
initializations, and the best mean validation score (line PR-AUC and design AUROC, averaged) wins.
The result file is updated after every training, and finished trainings are not repeated.

Usage::

    python scripts/eval/hyperparameters.py configs/main.yaml --out results/v2/hyperparameters.json
    python scripts/eval/hyperparameters.py configs/main.yaml --write-samples runs/trainval.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from argus.cache import atomic_write_text
from argus.dataset import write_samples
from argus.exp.prepare import prepare_all
from argus.exp.registry import make_model
from argus.exp.run import ExperimentConfig, load_samples
from argus.exp.splits import make_folds

#: Values tried for each setting; the first one is the default of ``TrainConfig``.
GRID: dict[str, list[Any]] = {
    "dim": [128, 64, 192],
    "layers": [3, 2, 4],
    "learning_rate": [2e-3, 1e-3, 5e-3],
    "dropout": [0.2, 0.1, 0.4],
    "focal_alpha": [0.75, 0.5, 0.9],
}


def candidates(count: int, seed: int = 0) -> list[dict[str, Any]]:
    """The defaults and ``count - 1`` other random points of the grid."""
    points = [dict(zip(GRID, values, strict=True)) for values in itertools.product(*GRID.values())]
    order = np.random.default_rng(seed).permutation(np.arange(1, len(points)))
    return [points[0], *(points[i] for i in order[: count - 1])]


def main() -> int:
    """Run the search."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--model", default="fusion-rgcn")
    parser.add_argument("--count", type=int, default=16, help="configurations in the first round")
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3, help="initializations of a finalist")
    parser.add_argument("--out", default="results/v2/hyperparameters.json")
    parser.add_argument("--write-samples", help="only write the train and validation samples")
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    generated, _, _ = load_samples(config)
    fold = make_folds("S1", generated, seed=0)[0]
    by_id = {s.id: s for s in generated}
    if args.write_samples:
        chosen = [by_id[i] for i in (*fold.train, *fold.val)]
        print(f"{args.write_samples}: {write_samples(args.write_samples, chosen)} samples")
        return 0

    from argus.text.embed import load_embeddings

    prepared, _ = prepare_all([by_id[i] for i in (*fold.train, *fold.val)])
    texts = {
        p.sample.id: load_embeddings(
            p.sample.files, config.embeddings["model"], config.embeddings["root"]
        )
        for p in prepared
    }
    missing = [i for i, t in texts.items() if t is None]
    if missing:
        raise SystemExit(f"{len(missing)} designs have no embeddings; run `argus text embed`")
    val_ids = set(fold.val)
    train = [p for p in prepared if p.sample.id not in val_ids]
    val = [p for p in prepared if p.sample.id in val_ids]

    out = Path(args.out)
    doc: dict[str, Any] = {"trials": []}
    if out.is_file():
        doc = json.loads(out.read_text(encoding="utf-8"))
    doc.update(
        model=args.model, embeddings=config.embeddings["model"],
        n_train=len(train), n_val=len(val), grid=GRID,
        score="mean of line PR-AUC and design AUROC on the validation designs of S1, seed 0",
    )  # fmt: skip

    def score(settings: dict[str, Any], seed: int) -> float:
        for trial in doc["trials"]:
            if trial["settings"] == settings and trial["seed"] == seed:
                return trial["score"]
        start = time.perf_counter()
        model = make_model(args.model, {**config.train, **settings})
        model.fit(train, val, texts, seed=seed)
        history = model.history
        best = max(history, key=lambda h: h["val"])
        trial = {
            "settings": settings, "seed": seed, "score": round(best["val"], 6),
            "best_epoch": best["epoch"], "epochs": len(history),
            "seconds": round(time.perf_counter() - start, 1),
        }  # fmt: skip
        doc["trials"].append(trial)
        atomic_write_text(out, json.dumps(doc, indent=1) + "\n")
        print(trial, flush=True)
        return trial["score"]

    points = candidates(args.count)
    first = [score(p, 0) for p in points]
    finalists = [points[i] for i in np.argsort(first)[::-1][: args.finalists]]
    means = [float(np.mean([score(p, s) for s in range(args.repeats)])) for p in finalists]
    doc["finalists"] = [
        {"settings": p, "mean_score": m} for p, m in zip(finalists, means, strict=True)
    ]
    doc["chosen"] = finalists[int(np.argmax(means))]
    atomic_write_text(out, json.dumps(doc, indent=1) + "\n")
    print("chosen:", doc["chosen"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
