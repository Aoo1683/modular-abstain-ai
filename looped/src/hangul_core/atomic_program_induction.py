"""E58: falsification-first short-program hypothesis induction from atomic ops.

Programs are short compositions of unary atomic operations on Z_7.  A
hypothesis is eliminated whenever one of its predicted outputs disagrees with
an observed mapping.  This is deliberately NOT a hand-written candidate-family
enumerator: all depth<=3 compositions are generated from atomic operations.
"""
from __future__ import annotations

from dataclasses import dataclass
import random


P = 7


def atomic_operations(p: int = P):
    """Return name -> unary function tuple for the primitive operations."""
    raw: dict[str, tuple[int, ...]] = {}
    for c in range(p):
        raw[f"add{c}"] = tuple((x + c) % p for x in range(p))
    for a in range(p):
        raw[f"mul{a}"] = tuple((a * x) % p for x in range(p))
    raw["sq"] = tuple((x * x) % p for x in range(p))
    for c in range(p):
        raw[f"if_eq_add1_{c}"] = tuple(
            (x + 1) % p if x == c else x for x in range(p)
        )
    # Dedupe atoms that agree as functions (e.g. add0 == mul1 == identity).
    ops: dict[str, tuple[int, ...]] = {}
    seen = set()
    for name, fn in raw.items():
        if fn not in seen:
            ops[name] = fn
            seen.add(fn)
    return ops


def build_program_hypotheses(max_depth: int = 3, p: int = P, extra_atoms=None):
    """Breadth-first enumeration of compositions up to max_depth.

    Returns (hypotheses, atoms) where hypotheses is a list of
    (values_tuple, program_tuple). Every distinct function gets a shortest
    program in the enumeration order (deterministic).
    """
    atoms = atomic_operations(p)
    if extra_atoms:
        for name, values in extra_atoms.items():
            atoms[str(name)] = tuple(int(v) for v in values)
    identity = tuple(range(p))
    best: dict[tuple[int, ...], tuple[str, ...]] = {identity: ()}
    frontier: dict[tuple[int, ...], tuple[str, ...]] = {identity: ()}
    for _depth in range(1, int(max_depth) + 1):
        new: dict[tuple[int, ...], tuple[str, ...]] = {}
        for fn, program in frontier.items():
            for name, atom in atoms.items():
                composed = tuple(atom[fn[x]] for x in range(p))
                if composed not in best:
                    best[composed] = program + (name,)
                    new[composed] = best[composed]
        frontier = new
    return [(fn, program) for fn, program in best.items()], atoms


@dataclass(frozen=True)
class ProgramHypothesis:
    values: tuple[int, ...]
    program: tuple[str, ...]

    def predict(self, x: int) -> int:
        return int(self.values[int(x)])


def execute_program(program, x: int, atoms=None, p: int = P) -> int:
    """Execute a program tuple on x (left to right composition)."""
    if atoms is None:
        atoms = atomic_operations(p)
    value = int(x)
    for name in program:
        value = int(atoms[name][value])
    return value


class AtomicProgramInducer:
    def __init__(self, max_depth: int = 3, p: int = P):
        self.p = int(p)
        raw, self.atoms = build_program_hypotheses(max_depth, self.p)
        self.hypotheses = [ProgramHypothesis(fn, prog) for fn, prog in raw]

    def consistent(self, demo_before, demo_after) -> list[ProgramHypothesis]:
        before = tuple(int(x) for x in demo_before)
        after = tuple(int(y) for y in demo_after)
        if len(before) != len(after):
            return []
        return [
            h for h in self.hypotheses
            if all(h.values[b] == a for b, a in zip(before, after))
        ]

    @staticmethod
    def candidate_answers(candidates, query: int) -> tuple[int, ...]:
        return tuple(sorted({h.values[int(query)] for h in candidates}))

    @staticmethod
    def choose_query(
        candidates, observed, query: int, strategy: str = "active",
        rng: random.Random | None = None,
    ):
        """Return an unobserved non-query state that discriminates candidates."""
        observed = set(int(x) for x in observed)
        options = [x for x in range(P if rng is None else 7)
                   if x not in observed and x != int(query)]
        if not options or len(candidates) <= 1:
            return None
        if strategy == "fixed":
            return options[0]
        if strategy == "random":
            if rng is None:
                rng = random.Random(0)
            return rng.choice(options)
        # expected remaining pair collisions after observing x (lower is better)
        best_x, best_score = None, None
        for x in options:
            counts: dict[int, int] = {}
            for h in candidates:
                y = h.values[x]
                counts[y] = counts.get(y, 0) + 1
            score = sum(v * v for v in counts.values()) / len(candidates)
            if best_score is None or score < best_score:
                best_x, best_score = x, score
        return best_x

    def run(
        self, target_values, demo_before, demo_after, query: int,
        max_queries: int = 3, strategy: str = "active", rng=None,
    ):
        """Simulate falsification loop against a known target function.

        Returns dict with success (only if all survivors agree on query),
        queries used, surviving count and candidates' answer tuple.
        """
        before = list(int(x) for x in demo_before)
        after = list(int(y) for y in demo_after)
        observed = set(before)
        cands = self.consistent(before, after)
        queries = 0
        while len(cands) > 1 and queries < max_queries:
            answers = self.candidate_answers(cands, query)
            if len(answers) == 1:
                break
            x = self.choose_query(cands, observed, query, strategy, rng)
            if x is None:
                break
            y = int(target_values[x])
            before.append(x)
            after.append(y)
            observed.add(x)
            cands = [h for h in cands if h.values[x] == y]
            queries += 1
        answers = self.candidate_answers(cands, query)
        return {
            "success": len(cands) > 0 and len(answers) == 1,
            "queries": queries,
            "survivors": len(cands),
            "answers": answers,
            "candidates": cands,
        }


__all__ = [
    "P", "atomic_operations", "build_program_hypotheses",
    "ProgramHypothesis", "execute_program", "AtomicProgramInducer",
]
