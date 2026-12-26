"""E45: affine candidate evidence, candidate answers, and active probe states."""
from __future__ import annotations

from .affine_induction import affine_functions, MODULUS


def affine_candidates(demo_before, demo_after, p: int = MODULUS):
    """All affine functions f(x)=a*x+b mod p matching the shown demos."""
    if len(demo_before) != len(demo_after):
        raise ValueError("demo before/after length mismatch")
    return [
        (a, b) for a, b in affine_functions(p)
        if all((a * x + b) % p == y for x, y in zip(demo_before, demo_after))
    ]


def affine_answer_candidates(demo_before, demo_after, query: int, p: int = MODULUS):
    if not 0 <= query < p:
        raise ValueError("query out of range")
    cands = affine_candidates(demo_before, demo_after, p)
    return cands, tuple(sorted({(a * query + b) % p for a, b in cands}))


def affine_probe_state(demo_before, query: int, p: int = MODULUS):
    """An unobserved non-query state, if one exists (symmetric candidate prior)."""
    seen = set(int(x) for x in demo_before)
    return next((s for s in range(p) if s not in seen and s != query), None)


__all__ = [
    "affine_candidates", "affine_answer_candidates", "affine_probe_state",
]
