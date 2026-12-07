"""Rung 2: a share head on frozen text embeddings.

Each answer option of a (question, group) cell gets a score from the question, option and group
embeddings. Options are unordered choices: the head sees no list position, so permuting an
item's options permutes its predictions. A softmax over the item's options gives the
predicted substantive shares. Groups enter through the embedding of their description, so
held-out groups and intersections can be scored.

The ``topline`` variant also sees the question's Overall shares and predicts a residual on their
log scale, so it starts from the topline baseline. Training minimizes soft cross-entropy against
the observed shares (KL up to a constant), unweighted across cells.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from subpopdm import baselines, features
from subpopdm.groups import OVERALL

MAX_OPTIONS = 10


@dataclass(frozen=True)
class Tensors:
    """Per-cell inputs, aligned with the rows of the cells frame."""

    item: torch.Tensor  # (N,) row in the question table
    group: torch.Tensor  # (N,) row in the group table
    option: torch.Tensor  # (N, MAX_OPTIONS) row in the option table, 0 where padded
    mask: torch.Tensor  # (N, MAX_OPTIONS) True for real options
    target: torch.Tensor  # (N, MAX_OPTIONS) observed shares, 0 where padded
    log_top: torch.Tensor  # (N, MAX_OPTIONS) log of the item's Overall shares


def _table(df: pd.DataFrame, key: str | list[str]) -> tuple[dict, torch.Tensor]:
    keys = (
        list(df[key].itertuples(index=False, name=None)) if isinstance(key, list) else list(df[key])
    )
    index = {k: i for i, k in enumerate(keys)}
    return index, torch.tensor(np.vstack(df["emb"].to_numpy()), dtype=torch.float32)


def embedding_tables(
    questions: pd.DataFrame, options: pd.DataFrame, groups: pd.DataFrame
) -> tuple[dict, dict, dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    qi, Q = _table(questions, baselines.ITEM)
    oi, Op = _table(options, "label")
    gi, G = _table(groups, "group_id")
    return qi, oi, gi, Q, Op, G


def build_tensors(cells: pd.DataFrame, qi: dict, oi: dict, gi: dict, eps: float) -> Tensors:
    n = len(cells)
    option = np.zeros((n, MAX_OPTIONS), dtype=np.int64)
    mask = np.zeros((n, MAX_OPTIONS), dtype=bool)
    target = np.zeros((n, MAX_OPTIONS), dtype=np.float32)
    top = cells.loc[cells["group_id"] == OVERALL, [*baselines.ITEM, "p"]]
    top_by_item = {tuple(r[:3]): r[3] for r in top.itertuples(index=False, name=None)}
    log_top = np.zeros((n, MAX_OPTIONS), dtype=np.float32)
    rows = zip(
        cells["survey"],
        cells["wave"],
        cells["qkey"],
        cells["option_labels"],
        cells["option_kinds"],
        cells["p"],
        strict=True,
    )
    for i, (survey, wave, qkey, labels, kinds, p) in enumerate(rows):
        sub = [
            features.label_key(lab)
            for lab, k in zip(labels, kinds, strict=True)
            if k == "substantive"
        ]
        k = len(sub)
        option[i, :k] = [oi[lab] for lab in sub]
        mask[i, :k] = True
        target[i, :k] = p
        t = top_by_item.get((survey, wave, qkey))
        if t is not None:
            log_top[i, :k] = np.log(t + eps)
    item = np.array(
        [qi[k] for k in zip(cells["survey"], cells["wave"], cells["qkey"], strict=True)]
    )
    group = np.array([gi[g] for g in cells["group_id"]])
    return Tensors(
        item=torch.from_numpy(item),
        group=torch.from_numpy(group),
        option=torch.from_numpy(option),
        mask=torch.from_numpy(mask),
        target=torch.from_numpy(target),
        log_top=torch.from_numpy(log_top),
    )


class ShareHead(nn.Module):
    def __init__(
        self,
        Q: torch.Tensor,
        Op: torch.Tensor,
        G: torch.Tensor,
        dim: int,
        hidden: int,
        dropout: float,
        topline: bool,
    ) -> None:
        super().__init__()
        self.register_buffer("Q", Q)
        self.register_buffer("Op", Op)
        self.register_buffer("G", G)
        d_in = Q.shape[1]
        self.q = nn.Linear(d_in, dim)
        self.o = nn.Linear(d_in, dim)
        self.g = nn.Linear(d_in, dim)
        self.topline = topline
        self.mlp = nn.Sequential(
            nn.Linear(7 * dim + int(topline), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        item: torch.Tensor,
        group: torch.Tensor,
        option: torch.Tensor,
        mask: torch.Tensor,
        log_top: torch.Tensor,
    ) -> torch.Tensor:
        """Log predicted shares, (B, MAX_OPTIONS), with -inf where padded."""
        u = self.q(self.Q[item])[:, None, :].expand(-1, MAX_OPTIONS, -1)
        w = self.g(self.G[group])[:, None, :].expand(-1, MAX_OPTIONS, -1)
        v = self.o(self.Op[option])
        x = [u, v, w, u * v, v * w, u * w, u * v * w]
        if self.topline:
            x.append(log_top[..., None])
        s = self.mlp(torch.cat(x, dim=-1)).squeeze(-1)
        if self.topline:
            s = s + log_top
        s = s.masked_fill(~mask, float("-inf"))
        return torch.log_softmax(s, dim=-1)


def soft_cross_entropy(
    log_p: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return -(target * log_p.masked_fill(~mask, 0.0)).sum(dim=1).mean()


def batches(idx: np.ndarray, size: int, rng: np.random.Generator | None):
    order = rng.permutation(idx) if rng is not None else idx
    for start in range(0, len(order), size):
        yield order[start : start + size]


def run_batch(model: ShareHead, t: Tensors, b: np.ndarray, device: str) -> tuple:
    bt = torch.from_numpy(b)
    args = (t.item[bt], t.group[bt], t.option[bt], t.mask[bt], t.log_top[bt])
    args = tuple(a.to(device) for a in args)
    return model(*args), t.target[bt].to(device), args[3]


@torch.no_grad()
def mean_loss(model: ShareHead, t: Tensors, idx: np.ndarray, size: int, device: str) -> float:
    model.eval()
    total = 0.0
    for b in batches(idx, size, None):
        log_p, target, mask = run_batch(model, t, b, device)
        total += float(soft_cross_entropy(log_p, target, mask)) * len(b)
    return total / max(len(idx), 1)


@torch.no_grad()
def predict(model: ShareHead, t: Tensors, size: int, device: str) -> list[np.ndarray]:
    model.eval()
    out = []
    for b in batches(np.arange(len(t.item)), size, None):
        log_p, _, mask = run_batch(model, t, b, device)
        p = log_p.exp().cpu().numpy()
        m = mask.cpu().numpy()
        out.extend(p[i, m[i]] for i in range(len(b)))
    return out
