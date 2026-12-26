"""Synthetic permutation-composition task.

An example is a token sequence

    [start_symbol, op_1, ..., op_L, QUERY, PAD, ...]

where every ``op_i`` is one of a fixed set of permutations of ``n_symbols``
symbols. The target is ``op_L(...op_1(start_symbol)...)``.  This isolates
algorithmic state tracking: the mapping from operation tokens to permutations
is fixed and tiny, while the required composition depth grows with L.

The task was chosen to probe depth extrapolation, not as a proxy for language
modelling.  Results on it say nothing about frontier-model capabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch


def make_generators(
    n_symbols: int = 5,
    n_ops: int = 4,
    *,
    family: str = "adjacent_swaps",
    seed: int = 7,
) -> torch.Tensor:
    """Return a ``[n_ops, n_symbols]`` permutation table.

    ``adjacent_swaps`` reproduces the swap-based S_n tracking family used in
    the RLT paper.  ``random`` samples distinct permutations and is a harder
    control.  A permutation table maps a symbol to its image: ``p[s]``.
    """
    if n_ops > n_symbols - 1 and family == "adjacent_swaps":
        raise ValueError("adjacent_swaps supports at most n_symbols - 1 ops")
    if n_ops < 1:
        raise ValueError("n_ops must be positive")

    if family == "adjacent_swaps":
        perms = []
        for i in range(n_ops):
            p = list(range(n_symbols))
            p[i], p[i + 1] = p[i + 1], p[i]
            perms.append(p)
        return torch.tensor(perms, dtype=torch.long)

    if family != "random":
        raise ValueError(f"unknown generator family: {family}")

    gen = torch.Generator().manual_seed(seed)
    seen: set[tuple[int, ...]] = set()
    perms_list: list[list[int]] = []
    while len(perms_list) < n_ops:
        p = torch.randperm(n_symbols, generator=gen).tolist()
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            perms_list.append(p)
    return torch.tensor(perms_list, dtype=torch.long)


@dataclass
class Batch:
    tokens: torch.Tensor
    query_pos: torch.Tensor
    target: torch.Tensor
    lengths: torch.Tensor


@dataclass
class PermutationTask:
    n_symbols: int = 5
    n_ops: int = 4
    family: str = "adjacent_swaps"
    generator_seed: int = 7
    generators: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.generators = make_generators(
            self.n_symbols,
            self.n_ops,
            family=self.family,
            seed=self.generator_seed,
        )
        self.start_offset = 0
        self.op_offset = self.n_symbols
        self.query_token = self.n_symbols + self.n_ops
        self.pad_token = self.query_token + 1
        self.vocab_size = self.pad_token + 1

    # ------------------------------------------------------------------
    def sample(
        self,
        batch_size: int,
        min_len: int,
        max_len: int,
        *,
        generator: torch.Generator | None = None,
        fixed_length: int | None = None,
        device: str | torch.device = "cpu",
    ) -> Batch:
        if fixed_length is not None:
            min_len = max_len = fixed_length
        if not (1 <= min_len <= max_len):
            raise ValueError(f"invalid length range {min_len}..{max_len}")

        if fixed_length is not None:
            lengths = torch.full((batch_size,), fixed_length, dtype=torch.long)
        else:
            lengths = torch.randint(
                min_len, max_len + 1, (batch_size,), generator=generator
            )
        max_l = int(lengths.max())

        start = torch.randint(
            0, self.n_symbols, (batch_size,), generator=generator
        )
        op_ids = torch.randint(
            0, self.n_ops, (batch_size, max_l), generator=generator
        )
        active = torch.arange(max_l)[None, :] < lengths[:, None]

        state = start.clone()
        for step in range(max_l):
            mask = active[:, step]
            if mask.any():
                state[mask] = self.generators[op_ids[mask, step], state[mask]]

        tokens = torch.full((batch_size, max_l + 2), self.pad_token, dtype=torch.long)
        tokens[:, 0] = start
        for step in range(max_l):
            mask = lengths > step
            tokens[mask, step + 1] = self.op_offset + op_ids[mask, step]
        query_pos = lengths + 1
        tokens[torch.arange(batch_size), query_pos] = self.query_token

        return Batch(
            tokens=tokens.to(device),
            query_pos=query_pos.to(device),
            target=state.to(device),
            lengths=lengths.to(device),
        )


def permutation_accuracy(
    logits: torch.Tensor, target: torch.Tensor
) -> float:
    return (logits.argmax(dim=-1) == target).float().mean().item()


def per_length_accuracy(
    model,
    task: PermutationTask,
    lengths: Iterable[int],
    *,
    examples_per_length: int = 512,
    batch_size: int = 256,
    seed: int = 1234,
    extra_steps: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[int, float]:
    """Evaluate a model on fresh, fixed-seed examples at each length."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    out: dict[int, float] = {}
    with torch.no_grad():
        for length in lengths:
            correct = 0
            seen = 0
            while seen < examples_per_length:
                n = min(batch_size, examples_per_length - seen)
                batch = task.sample(
                    n, length, length, generator=gen, device=device
                )
                if extra_steps is None:
                    logits, _ = model(batch.tokens, batch.query_pos)
                else:
                    logits, _ = model(
                        batch.tokens, batch.query_pos, steps=extra_steps
                    )
                correct += int((logits.argmax(-1) == batch.target).sum().item())
                seen += n
            out[int(length)] = correct / seen
    if was_training:
        model.train()
    return out
