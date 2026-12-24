"""How far from chance a network is on Trust-Hub that never saw a label.

The control with shuffled labels is compared with a random ranking of lines. A network is not a
random ranking: it gives similar scores to similar circuits, and 27 of the 47 infected Trust-Hub
designs share one host. This script gives the released network random weights, without any training,
and measures the same two values. A shuffled control that is no further from chance than these
networks shows no leak.

Usage: python scripts/eval/untrained_control.py [--seeds 12] [-o results/v2/untrained_control.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def randomize(net: object, seed: int) -> None:
    """Give every parameter of a network a new random start value."""
    import torch

    torch.manual_seed(1000 + seed)
    done: set[int] = set()
    for module in net.modules():  # type: ignore[attr-defined]
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
            done.update(id(w) for w in module.parameters())
    for weight in net.parameters():  # type: ignore[attr-defined]
        if id(weight) not in done:
            torch.nn.init.normal_(weight, std=0.1)


def main() -> None:
    """Measure and write the result."""
    from sklearn.metrics import roc_auc_score

    from argus.dataset import read_samples
    from argus.exp.metrics import design_score
    from argus.exp.prepare import prepare_all
    from argus.ml.train import FusionModel
    from argus.text.embed import load_embeddings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", default="data/trusthub/samples.jsonl")
    parser.add_argument("--checkpoint", default="models/v2/model.pt")
    parser.add_argument("--embeddings", default="data/emb")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("-o", "--output", default="results/v2/untrained_control.json")
    args = parser.parse_args()

    prepared, _ = prepare_all(list(read_samples(args.samples)), 1)
    texts = {
        p.sample.id: load_embeddings(p.sample.files, "hash", args.embeddings) for p in prepared
    }
    model, _ = FusionModel.load(args.checkpoint, "cpu")
    rows = []
    for seed in range(args.seeds):
        randomize(model.net, seed)
        rng = np.random.default_rng(seed)
        infected = [p.sample.is_trojan for p in prepared]
        scores: dict[str, list[float]] = {"untrained": [], "random": []}
        lines: dict[str, list[float]] = {"untrained": [], "random": []}
        for p in prepared:
            labels = p.y_line[p.ranked]
            found = {
                "untrained": model.predict(p, texts[p.sample.id])[p.ranked],
                "random": rng.random(int(p.ranked.sum())),
            }
            for name, values in found.items():
                scores[name].append(design_score(values))
                if labels.any() and not labels.all():
                    lines[name].append(roc_auc_score(labels, values))
        row = {"seed": seed}
        for name in scores:
            row[f"{name}_design_auroc"] = round(float(roc_auc_score(infected, scores[name])), 4)
            row[f"{name}_line_auroc"] = round(float(np.mean(lines[name])), 4)
        rows.append(row)
        print(row, flush=True)
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0] if k != "seed"}
    std = {k: round(float(np.std([r[k] for r in rows], ddof=1)), 4) for k in mean}
    doc = {"designs": len(prepared), "mean": mean, "std": std, "networks": rows}
    Path(args.output).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"mean": mean, "std": std}))


if __name__ == "__main__":
    main()
