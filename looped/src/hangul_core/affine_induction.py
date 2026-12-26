"""E26: affine-function induction on Z_7 from two demonstrations (negative probe)."""
from __future__ import annotations

import itertools
import random
from typing import Sequence

from .permutation_induction import Episode


MODULUS = 7


def affine_functions(p: int = MODULUS) -> list[tuple[int, int]]:
    return [(a, b) for a in range(p) for b in range(p)]


def affine_split(
    p: int = MODULUS, train_count: int = 37, seed: int = 20261226
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    funcs = affine_functions(p)
    random.Random(seed).shuffle(funcs)
    return funcs[:train_count], funcs[train_count:]


def apply_affine(func: tuple[int, int], x: int, p: int = MODULUS) -> int:
    a, b = func
    return (a * x + b) % p


def build_affine_episodes(funcs: Sequence[tuple[int, int]], p: int = MODULUS) -> list[Episode]:
    episodes: list[Episode] = []
    for func in funcs:
        for x1, x2 in itertools.combinations(range(p), 2):
            for order in ((x1, x2), (x2, x1)):
                for query in range(p):
                    tokens: list[int] = []
                    for x in order:
                        tokens.extend([x, p + apply_affine(func, x, p)])
                    tokens.append(2 * p + query)
                    episodes.append(Episode(
                        tokens=tuple(tokens), target=apply_affine(func, query, p),
                        query_state=query, query_seen=query in order,
                        permutation=tuple(func),  # reuse the type; not a permutation field
                    ))
    return episodes


def solve_affine_from_demos(demo_before: Sequence[int], demo_after: Sequence[int], query: int, p: int = MODULUS):
    """Exact candidate enumeration baseline (not a neural method)."""
    if len(set(demo_before)) < 2:
        return None
    matching = [
        (a, b) for a, b in affine_functions(p)
        if all((a * x + b) % p == y for x, y in zip(demo_before, demo_after))
    ]
    if len(matching) != 1:
        return None
    return apply_affine(matching[0], query, p)


__all__ = [
    "MODULUS", "affine_functions", "affine_split", "apply_affine",
    "build_affine_episodes", "solve_affine_from_demos",
]
