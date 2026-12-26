"""E61: short tool-sequence composition with example verification and call costs."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .tools import ToolCall, ToolRegistry, ToolResult


TOOL_NAMES = ("seq_add1", "seq_mul2", "seq_sq", "seq_mul6", "seq_add4")


def build_unary_tool_registry() -> ToolRegistry:
    """Five unary operations on Z7 wrapped as real ToolRegistry tools."""
    defs = {
        "seq_add1": lambda x: (x + 1) % 7,
        "seq_mul2": lambda x: (x * 2) % 7,
        "seq_sq": lambda x: (x * x) % 7,
        "seq_mul6": lambda x: (x * 6) % 7,   # negation
        "seq_add4": lambda x: (x + 4) % 7,
    }
    reg = ToolRegistry()
    for name, fn in defs.items():
        def handler(arguments, _fn=fn, _name=name):
            x = int(arguments["x"])
            if not 0 <= x <= 6:
                return ToolResult(False, error="x out of range 0..6")
            y = int(_fn(x))
            return ToolResult(True, str(y), details={"tool": _name, "x": x, "y": y})
        reg.register(name, f"unicode Z7 unary operation {name} (arguments: x)", handler)
    return reg


@dataclass
class ComposerResult:
    answer: int | None
    answer_candidates: tuple[int, ...]
    consistent_plans: tuple[tuple[str, ...], ...]
    calls: int


class ToolSequenceComposer:
    def __init__(self, registry: ToolRegistry, tool_names=TOOL_NAMES, max_depth: int = 3):
        self.registry = registry
        self.tool_names = tuple(tool_names)
        self.max_depth = int(max_depth)
        self.calls = 0

    def _call(self, name: str, x: int) -> int:
        self.calls += 1
        r = self.registry.call(ToolCall(name, {"x": int(x)}))
        if not r.ok:
            raise RuntimeError(r.error)
        return int(r.output)

    def _apply_naive(self, plan, xs):
        out = []
        for x in xs:
            v = int(x)
            for name in plan:
                v = self._call(name, v)
            out.append(v)
        return tuple(out)

    def _apply_cached(self, plan, xs, mode: str):
        # prefix_values[prefix] = tuple of values on all xs
        # value_cache sharing can additionally merge identical (tool, x) calls.
        xs_tuple = tuple(int(x) for x in xs)
        if (
            not hasattr(self, "_prefix_values")
            or self._prefix_cache_mode != mode
            or getattr(self, "_prefix_cache_xs", None) != xs_tuple
        ):
            self._prefix_values = {(): xs_tuple}
            self._value_cache = {}
            self._prefix_cache_mode = mode
            self._prefix_cache_xs = xs_tuple
        if plan in self._prefix_values:
            return self._prefix_values[plan]
        prefix = plan[:-1]
        base = self._apply_cached(prefix, xs, mode)
        name = plan[-1]
        vals = []
        for v in base:
            if mode == "memo":
                key = (name, int(v))
                if key not in self._value_cache:
                    self._value_cache[key] = self._call(name, v)
                vals.append(self._value_cache[key])
            else:
                vals.append(self._call(name, v))
        self._prefix_values[plan] = tuple(vals)
        return tuple(vals)

    def solve(
        self, demo_before, demo_after, query: int, mode: str = "memo",
    ) -> ComposerResult:
        """Enumerate short sequences; only survivors of all demos count.

        mode: naive (no caching), prefix (prefix tree cache), memo (also call memo).
        """
        self.calls = 0
        self._prefix_cache_mode = None
        self._prefix_cache_xs = None
        before = tuple(int(x) for x in demo_before)
        after = tuple(int(y) for y in demo_after)
        plans = []
        for depth in range(1, self.max_depth + 1):
            plans.extend(product(self.tool_names, repeat=depth))
        survivors = []
        answers = set()
        for plan in plans:
            if mode == "naive":
                out = self._apply_naive(plan, before)
            else:
                out = self._apply_cached(plan, before, mode)
            if out == after:
                survivors.append(plan)
                if mode == "naive":
                    answers.add(self._apply_naive(plan, (query,))[0])
                else:
                    answers.add(self._apply_cached(plan, (query,), mode)[0])
        answers = tuple(sorted(answers))
        return ComposerResult(
            answer=answers[0] if len(answers) == 1 else None,
            answer_candidates=answers,
            consistent_plans=tuple(survivors),
            calls=self.calls,
        )


__all__ = [
    "TOOL_NAMES", "build_unary_tool_registry", "ComposerResult", "ToolSequenceComposer",
]
