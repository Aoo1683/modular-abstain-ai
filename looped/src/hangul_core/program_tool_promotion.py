"""E59: promote a validated atomic-program hypothesis into a temporary tool."""
from __future__ import annotations

from .atomic_program_induction import execute_program
from .tools import ToolCall, ToolRegistry, ToolResult


class ProgramToolPromoter:
    def __init__(self, registry: ToolRegistry, atoms, prefix: str = "induced_rule"):
        self.registry = registry
        self.atoms = atoms
        self.prefix = prefix
        self.counter = 0
        self.promoted: dict[str, object] = {}

    def promote(self, hypothesis) -> str:
        """Register a unique, validated hypothesis as a temporary registry tool.

        The handler executes the stored program at call time and checks the
        result against the validated values table; on mismatch it fails rather
        than returning an answer.
        """
        name = f"{self.prefix}_{self.counter}"
        while name in self.registry.names():
            self.counter += 1
            name = f"{self.prefix}_{self.counter}"
        self.counter += 1
        program = tuple(hypothesis.program)
        values = tuple(int(v) for v in hypothesis.values)

        def handler(arguments, _program=program, _values=values):
            x = int(arguments["x"])
            if not 0 <= x < len(_values):
                return ToolResult(False, error="x out of range for induced rule")
            out = execute_program(_program, x, self.atoms)
            if out != _values[x]:
                return ToolResult(
                    False,
                    error="promoted program execution disagreed with validated values",
                )
            return ToolResult(
                True, str(out),
                details={"x": x, "y": out, "program": list(_program), "kind": "induced_program"},
            )

        self.registry.register(
            name,
            f"임시 발명 도구: 검증된 원자 프로그램 {program} (입력 x=0..6, arguments: x)",
            handler,
        )
        self.promoted[name] = hypothesis
        return name

    def demote(self, name: str) -> bool:
        if name not in self.promoted:
            return False
        del self.promoted[name]
        return self.registry.unregister(name)

    def call(self, name: str, x: int) -> ToolResult:
        return self.registry.call(ToolCall(name, {"x": int(x)}))


__all__ = ["ProgramToolPromoter"]
