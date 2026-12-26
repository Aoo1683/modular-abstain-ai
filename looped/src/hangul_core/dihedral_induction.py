"""E27: dihedral function induction on Z_7 (shift and reflection rules)."""
from __future__ import annotations

import random
from typing import Sequence

from .affine_induction import apply_affine, build_affine_episodes


MODULUS = 7


def dihedral_functions(p: int = MODULUS) -> list[tuple[int, int]]:
    """f(x)=x+k (shifts) and f(x)=k-x (reflections), as (a,b) affine pairs."""
    return [(1, k) for k in range(p)] + [(p - 1, k) for k in range(p)]


def dihedral_split(
    p: int = MODULUS, train_count: int = 10, seed: int = 20261226
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    funcs = dihedral_functions(p)
    random.Random(seed).shuffle(funcs)
    return funcs[:train_count], funcs[train_count:]


def build_dihedral_episodes(funcs: Sequence[tuple[int, int]], p: int = MODULUS):
    return build_affine_episodes(funcs, p=p)


def solve_dihedral_from_demos(
    demo_before: Sequence[int], demo_after: Sequence[int], query: int, p: int = MODULUS
):
    if len(set(demo_before)) < 2:
        return None
    matching = [
        f for f in dihedral_functions(p)
        if all(apply_affine(f, x, p) == y for x, y in zip(demo_before, demo_after))
    ]
    if len(matching) != 1:
        return None
    return apply_affine(matching[0], query, p)


__all__ = [
    "MODULUS", "dihedral_functions", "dihedral_split",
    "build_dihedral_episodes", "solve_dihedral_from_demos",
]
