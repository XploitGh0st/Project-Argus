"""Train and run the fusion network."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from argus.exp.metrics import DesignResult, summarize
from argus.exp.prepare import Prepared
from argus.ml.models import FusionNet, line_logits
from argus.ml.tensors import Batch, FeatureScaler, GraphOptions, TextTable, collate
from argus.ml.text import TextReducer

__all__ = ["FusionModel", "TrainConfig", "focal_loss", "merge", "seed_everything"]


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters. They are chosen on validation data only."""

    arch: str = "rgcn"
    dim: int = 128
    layers: int = 3
    dropout: float = 0.2
    text_dim: int = 128
    epochs: int = 60
    patience: int = 12
    batch_designs: int = 16
    max_batch_nodes: int = 40_000
    learning_rate: float = 2e-3
    weight_decay: float = 1e-2
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    line_weight: float = 1.0
    design_weight: float = 0.2
    top_k: int = 5
    options: GraphOptions = field(default_factory=GraphOptions)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float, gamma: float
) -> torch.Tensor:
    """Focal loss (Lin et al., 2017), normalized by the number of positives."""
    if len(logits) == 0:
        return logits.sum()
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    miss = torch.where(targets > 0.5, 1 - probability, probability)
    weight = torch.where(targets > 0.5, alpha, 1 - alpha)
    return (weight * miss.pow(gamma) * loss).sum() / targets.sum().clamp_min(1.0)


def merge(batches: Sequence[Batch]) -> Batch:
    """Disjoint union of batches that are already on the training device."""
    if len(batches) == 1:
        return batches[0]
    nodes = np.cumsum([0] + [len(b.y) for b in batches])
    lines = np.cumsum([0] + [len(b.y_line) for b in batches])
    designs = np.cumsum([0] + [len(b.y_design) for b in batches])

    def cat(name: str, offsets: np.ndarray | None = None) -> torch.Tensor:
        values = [getattr(b, name) for b in batches]
        if offsets is not None:
            values = [v + int(o) for v, o in zip(values, offsets, strict=False)]
        return torch.cat(values, dim=-1 if name == "edge_index" else 0)

    has_text = batches[0].text is not None
    return Batch(
        x=cat("x"),
        is_line=cat("is_line"),
        text=cat("text") if has_text else None,
        module=cat("module") if has_text else None,
        line_of=torch.cat(
            [torch.where(b.line_of >= 0, b.line_of + int(o), -1)
             for b, o in zip(batches, lines, strict=False)]
        ),
        sample_of=cat("sample_of", designs),
        edge_index=cat("edge_index", nodes),
        relation=cat("relation"),
        y=cat("y"),
        pair_node=cat("pair_node", nodes),
        pair_line=cat("pair_line", lines),
        ranked=cat("ranked"),
        y_line=cat("y_line"),
        line_sample=cat("line_sample", designs),
        y_design=cat("y_design"),
    )  # fmt: skip


def _design_logits(batch: Batch, lines: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of each design's ``k`` largest ranked line logits."""
    out = []
    for i in range(len(batch.y_design)):
        own = lines[(batch.line_sample == i) & batch.ranked]
        out.append(own.topk(min(k, len(own))).values.mean() if len(own) else lines.sum() * 0)
    return torch.stack(out)


class FusionModel:
    """The trained detector: network, feature scaling, text reduction and temperature."""

    def __init__(self, config: TrainConfig, device: str | None = None) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net: FusionNet | None = None
        self.scaler: FeatureScaler | None = None
        self.reducer: TextReducer | None = None
        self.temperature = 1.0
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------------ inputs
    def _batch(self, p: Prepared, text: Any | None) -> Batch:
        assert self.scaler is not None
        tables = None
        if self.config.options.use_text:
            if text is None or self.reducer is None:
                raise ValueError(f"{p.sample.id}: this model needs text embeddings")
            if len(text.lines) != len(p.lines):
                raise ValueError(
                    f"{p.sample.id}: {len(text.lines)} line embeddings for {len(p.lines)} lines"
                )
            tables = [TextTable(self.reducer(text.lines), self.reducer(text.module))]
        return collate([p], self.config.options, self.scaler, tables)

    # ---------------------------------------------------------------- training
    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
        verbose: bool = False,
    ) -> FusionModel:
        """Train with early stopping on validation localization and detection.

        Args:
            train, val: prepared samples; no base design may be in both.
            texts: line embeddings (:class:`argus.text.embed.LineEmbeddings`) per sample id.
            seed: initialization and batch order.
            verbose: print one line per epoch.
        """
        cfg = self.config
        seed_everything(seed)
        texts = texts or {}
        self.scaler = FeatureScaler([cfg.options.matrix(p) for p in train])
        if cfg.options.use_text:
            self.reducer = TextReducer(
                [texts[p.sample.id].lines for p in train], cfg.text_dim, seed
            )
        train_batches = [self._batch(p, texts.get(p.sample.id)).to(self.device) for p in train]
        val_batches = [self._batch(p, texts.get(p.sample.id)).to(self.device) for p in val]
        self.net = FusionNet(
            train_batches[0].x.shape[1],
            self.reducer.dim if self.reducer else 0,
            cfg.arch,
            cfg.dim,
            cfg.layers,
            cfg.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        order = np.random.default_rng(seed)
        steps = max(1, len(self._schedule(train_batches, order)))
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, cfg.learning_rate, total_steps=int(cfg.epochs * steps * 1.3), pct_start=0.1
        )
        best_score, best_state, stale = -np.inf, None, 0
        for epoch in range(cfg.epochs):
            start = time.perf_counter()
            self.net.train()
            total = 0.0
            groups = self._schedule(train_batches, order)
            for group in groups:
                batch = merge([train_batches[i] for i in group])
                logits = self._forward(batch)
                lines = line_logits(batch, logits)
                loss = focal_loss(logits, batch.y, cfg.focal_alpha, cfg.focal_gamma)
                loss = loss + cfg.line_weight * focal_loss(
                    lines[batch.ranked], batch.y_line[batch.ranked],
                    cfg.focal_alpha, cfg.focal_gamma,
                )  # fmt: skip
                if cfg.design_weight:
                    loss = loss + cfg.design_weight * F.binary_cross_entropy_with_logits(
                        _design_logits(batch, lines, cfg.top_k), batch.y_design
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                if schedule.last_epoch < schedule.total_steps - 1:
                    schedule.step()
                total += float(loss.detach())
            score = self._validate(val, val_batches)
            self.history.append(
                {"epoch": epoch, "loss": total / len(groups), "val": score,
                 "seconds": time.perf_counter() - start}
            )  # fmt: skip
            if verbose:
                print(self.history[-1], flush=True)
            if score > best_score:
                best_score, stale = score, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self._calibrate(val_batches)
        return self

    def _schedule(self, batches: Sequence[Batch], rng: np.random.Generator) -> list[list[int]]:
        """Random groups of designs."""
        return self._groups(rng.permutation(len(batches)), batches)

    def _groups(self, order: Iterable[int], batches: Sequence[Batch]) -> list[list[int]]:
        """Consecutive groups of designs, bounded in number and in total nodes."""
        groups: list[list[int]] = [[]]
        nodes = 0
        for i in order:
            size = len(batches[i].y)
            full = len(groups[-1]) >= self.config.batch_designs
            if groups[-1] and (full or nodes + size > self.config.max_batch_nodes):
                groups.append([])
                nodes = 0
            groups[-1].append(int(i))
            nodes += size
        return groups

    def _forward(self, batch: Batch) -> torch.Tensor:
        """Node logits; on a GPU in bfloat16, which halves the memory."""
        assert self.net is not None
        cuda = self.device.type == "cuda"
        with torch.autocast(self.device.type, torch.bfloat16, enabled=cuda):
            return self.net(batch).float()

    @torch.no_grad()
    def _lines(self, batch: Batch) -> torch.Tensor:
        assert self.net is not None
        self.net.eval()
        return line_logits(batch, self._forward(batch))

    def _validate(self, val: Sequence[Prepared], batches: Sequence[Batch]) -> float:
        """Mean of line PR-AUC (macro over designs) and design AUROC."""
        results = []
        for group in self._groups(range(len(batches)), batches):
            scores = self._lines(merge([batches[i] for i in group])).cpu().numpy()
            start = 0
            for p in (val[i] for i in group):
                own = scores[start : start + len(p.lines)]
                start += len(p.lines)
                results.append(
                    DesignResult(p.sample.id, p.sample.base, p.sample.is_trojan,
                                 own[p.ranked], p.y_line[p.ranked])
                )  # fmt: skip
        metrics = summarize(results, self.config.top_k)
        parts = [metrics.get("line_pr_auc", np.nan), metrics["design_auroc"]]
        finite = [x for x in parts if np.isfinite(x)]
        return float(np.mean(finite)) if finite else 0.0

    def _calibrate(self, batches: Sequence[Batch]) -> None:
        """Temperature scaling (Guo et al., 2017) on the validation lines."""
        if not batches:
            return
        from scipy.optimize import minimize_scalar

        logits = torch.cat([self._lines(b)[b.ranked] for b in batches])
        targets = torch.cat([b.y_line[b.ranked] for b in batches])

        def loss(log_temperature: float) -> float:
            scaled = logits / float(np.exp(log_temperature))
            return float(F.binary_cross_entropy_with_logits(scaled, targets))

        found = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20)), method="bounded")
        self.temperature = float(np.exp(found.x))

    # --------------------------------------------------------------- inference
    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Calibrated Trojan probability of every code line of a design."""
        batch = self._batch(p, text).to(self.device)
        return torch.sigmoid(self._lines(batch) / self.temperature).cpu().numpy()

    # -------------------------------------------------------------- checkpoint
    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Write a checkpoint that :meth:`load` can read without the training data."""
        if self.net is None or self.scaler is None:
            raise ValueError("the model is not trained")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "n_features": self.net.features.in_features,
                "state": {k: v.cpu() for k, v in self.net.state_dict().items()},
                "scaler": {
                    "mean": torch.as_tensor(self.scaler.mean),
                    "std": torch.as_tensor(self.scaler.std),
                },
                "reducer": (
                    {k: torch.as_tensor(v) for k, v in self.reducer.state().items()}
                    if self.reducer
                    else None
                ),
                "temperature": self.temperature,
                "extra": extra or {},
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> tuple[FusionModel, dict]:
        """Read a checkpoint; returns the model and the ``extra`` dictionary."""
        doc = torch.load(Path(path), map_location="cpu", weights_only=True)
        fields = dict(doc["config"])
        fields["options"] = GraphOptions(**fields["options"])
        model = cls(TrainConfig(**fields), device)
        scaler = FeatureScaler.__new__(FeatureScaler)
        scaler.mean = doc["scaler"]["mean"].numpy()
        scaler.std = doc["scaler"]["std"].numpy()
        model.scaler = scaler
        if doc["reducer"] is not None:
            model.reducer = TextReducer.from_state(
                {k: v.numpy() for k, v in doc["reducer"].items()}
            )
        cfg = model.config
        model.net = FusionNet(
            doc["n_features"], model.reducer.dim if model.reducer else 0,
            cfg.arch, cfg.dim, cfg.layers, cfg.dropout,
        ).to(model.device)  # fmt: skip
        model.net.load_state_dict(doc["state"])
        model.temperature = doc["temperature"]
        return model, doc["extra"]
