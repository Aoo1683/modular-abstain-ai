"""E22: in-context induction of unseen permutations from demonstrations.

States are abstract ids 0..n-1.  A training episode contains three demo pairs
(x→f(x)) and a query state; the label is f(query) for an unknown permutation
f.  The test set holds out entire permutations (not just episodes), so success
requires using the demonstrations/permutation structure rather than memorizing
rules seen during training.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class Episode:
    tokens: tuple[int, ...]
    target: int
    query_state: int
    query_seen: bool
    permutation: tuple[int, ...]


def permutation_split(*, n_states: int = 4, train_count: int = 16, seed: int = 20261226):
    perms = list(itertools.permutations(range(n_states)))
    rng = random.Random(seed)
    rng.shuffle(perms)
    return perms[:train_count], perms[train_count:]


def build_permutation_episodes(perms: Sequence[tuple[int, ...]], n_states: int = 4) -> list[Episode]:
    """Every 3-demo set/order and every query state for each permutation."""
    episodes: list[Episode] = []
    for perm in perms:
        for omit in range(n_states):
            demo_inputs = [s for s in range(n_states) if s != omit]
            for query in range(n_states):
                for order in itertools.permutations(demo_inputs):
                    tokens: list[int] = []
                    for s in order:
                        tokens.extend([s, n_states + perm[s]])
                    tokens.append(2 * n_states + query)
                    episodes.append(Episode(
                        tokens=tuple(tokens), target=int(perm[query]),
                        query_state=query, query_seen=query in demo_inputs,
                        permutation=perm,
                    ))
    return episodes


def build_sampled_permutation_episodes(
    perms: Sequence[tuple[int, ...]], n_states: int = 6,
    orders_per_pair: int = 1, seed: int = 0,
) -> list[Episode]:
    """One episode per (omitted demo input, query) per sampled demo order.

    For n=6 the exhaustive 5! order enumeration would create 4,320 episodes
    per permutation, so E25 samples a controlled number of orders instead.
    """
    rng = random.Random(seed)
    episodes: list[Episode] = []
    for perm in perms:
        for omit in range(n_states):
            demo_inputs = [s for s in range(n_states) if s != omit]
            for query in range(n_states):
                for _ in range(orders_per_pair):
                    order = list(demo_inputs)
                    rng.shuffle(order)
                    tokens: list[int] = []
                    for s in order:
                        tokens.extend([s, n_states + perm[s]])
                    tokens.append(2 * n_states + query)
                    episodes.append(Episode(
                        tokens=tuple(tokens), target=int(perm[query]),
                        query_state=query, query_seen=query in demo_inputs,
                        permutation=perm,
                    ))
    return episodes


class InContextPermutationCore(nn.Module):
    """Tiny full-attention sequence core: demo pairs + role-tagged query → answer."""

    def __init__(
        self, n_states: int = 4, d_model: int = 64, n_heads: int = 4,
        d_ff: int = 128, n_layers: int = 2, max_pos: int = 7,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_states = n_states
        self.d_model = d_model
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.embed = nn.Embedding(3 * n_states, d_model)
        self.pos = nn.Embedding(max_pos, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=self.dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_states)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.pos(positions)[None, :, :]
        x = self.encoder(x)
        return self.head(x[:, -1])

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def save(self, path: str | Path, config: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "n_states": self.n_states, "d_model": self.d_model,
                "n_heads": self.n_heads, "d_ff": self.d_ff,
                "n_layers": self.n_layers,
                "max_pos": self.pos.num_embeddings,
                "dropout": self.dropout,
                "n_parameters": self.n_parameters, **(config or {}),
            },
        }, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> tuple["InContextPermutationCore", dict[str, Any]]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        model = cls(
            n_states=int(cfg["n_states"]), d_model=int(cfg["d_model"]),
            n_heads=int(cfg.get("n_heads", 4)), d_ff=int(cfg.get("d_ff", 128)),
            n_layers=int(cfg.get("n_layers", 2)),
            max_pos=int(cfg["max_pos"]), dropout=float(cfg.get("dropout", 0.0)),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        return model, cfg


__all__ = [
    "Episode", "permutation_split", "build_permutation_episodes",
    "build_sampled_permutation_episodes",
    "InContextPermutationCore",
]
