"""E50: external tool-call protocol and an exact task-simulation tool."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class ToolResult:
    ok: bool
    output: str | None = None
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, tuple[str, Callable[[dict[str, Any]], ToolResult]]] = {}
        self.call_history: list[dict] = []

    def register(
        self, name: str, description: str,
        handler: Callable[[dict[str, Any]], ToolResult],
    ) -> None:
        self._tools[name] = (description, handler)

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def merge(self, other: "ToolRegistry") -> tuple[str, ...]:
        """Merge all tools from another registry, rejecting name collisions."""
        names = []
        for name, (description, handler) in other._tools.items():
            if name in self._tools:
                raise ValueError(f"duplicate tool name during merge: {name}")
            self._tools[name] = (description, handler)
            names.append(name)
        return tuple(names)

    def describe(self) -> str:
        return "\n".join(f"- {name}: {desc}" for name, (desc, _h) in self._tools.items())

    def call(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        if call.name not in self._tools:
            result = ToolResult(False, error=f"unknown tool: {call.name}")
        else:
            _description, handler = self._tools[call.name]
            try:
                result = handler(call.arguments)
            except Exception as exc:  # tool boundary exposes errors instead of guessing
                result = ToolResult(False, error=f"{type(exc).__name__}: {exc}")
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.call_history.append({
            "name": call.name,
            "arguments": call.arguments,
            "ok": result.ok,
            "output": result.output,
            "error": result.error,
            "latency_ms": latency_ms,
        })
        return result


def exact_task_solver(systems: dict[str, Any]) -> Callable[[dict[str, Any]], ToolResult]:
    def run(arguments: dict[str, Any]) -> ToolResult:
        task = arguments["task"]
        prompt = arguments["prompt"]
        if task not in systems:
            return ToolResult(False, error=f"unknown task: {task}")
        knowledge = systems[task].knowledge
        if task == "box_move":
            parsed = knowledge.parse_box_prompt(prompt)
        else:
            parsed = knowledge.parse_color_prompt(prompt)
        trace = knowledge.apply_sequence(parsed.start_state_id, parsed.operation_ids)
        answer = knowledge.state_name(trace[-1])
        if task == "box_move":
            # The box task asks for the object at a queried position, not the
            # whole state string (e.g. state '공,사과,열쇠' + 묻기: 오른쪽 → '열쇠').
            answer = answer.split(knowledge.state_separator)[int(parsed.query_position_id)]
        return ToolResult(
            True, output=str(answer),
            details={"task": task, "n_steps": len(trace) - 1, "trace_state_ids": list(trace)},
        )
    return run


def build_default_registry(systems: dict[str, Any]) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        "exact_task_solver",
        "지식 팩의 전이표로 다섯 과제의 답을 정확히 시뮬레이션합니다. argument: task, prompt",
        exact_task_solver(systems),
    )
    reg.register(
        "affine_candidate_search",
        "예시 쌍으로 affine 후보 f(x)=a*x+b mod7을 열거합니다. arguments: demo_before, demo_after, query",
        _affine_candidate_tool,
    )
    reg.register(
        "dihedral_candidate_search",
        "예시 쌍으로 D7 후보(이동·반사 14함수)를 열거합니다. arguments: demo_before, demo_after, query",
        _dihedral_candidate_tool,
    )
    reg.register(
        "permutation_candidate_search",
        "부분 순열 예시의 후보 답·probe 상태를 계산합니다. arguments: n_states, demo_before, demo_after, query",
        _permutation_candidate_tool,
    )
    return reg


def _affine_candidate_tool(arguments: dict[str, Any]) -> ToolResult:
    from .affine_evidence import affine_answer_candidates, affine_probe_state
    before = tuple(int(x) for x in arguments["demo_before"])
    after = tuple(int(x) for x in arguments["demo_after"])
    query = int(arguments["query"])
    cands, answers = affine_answer_candidates(before, after, query, 7)
    if not cands:
        return ToolResult(True, "inconsistent", details={
            "status": "inconsistent", "n_candidates": 0,
            "answer_candidates": [], "probe_state": None, "candidate_functions": [],
        })
    if len(answers) == 1:
        return ToolResult(
            True, str(answers[0]), details={
                "status": "decided", "n_candidates": len(cands),
                "answer_candidates": list(answers), "probe_state": None,
                "candidate_functions": [list(f) for f in cands],
            },
        )
    probe = affine_probe_state(before, query, 7)
    return ToolResult(
        True, "ambiguous:" + ",".join(map(str, answers)),
        details={
            "status": "ambiguous", "n_candidates": len(cands),
            "answer_candidates": list(answers), "probe_state": probe,
            "candidate_functions": [list(f) for f in cands],
        },
    )


def _dihedral_candidate_tool(arguments: dict[str, Any]) -> ToolResult:
    from .dihedral_induction import dihedral_functions
    before = tuple(int(x) for x in arguments["demo_before"])
    after = tuple(int(x) for x in arguments["demo_after"])
    query = int(arguments["query"])
    cands = [
        f for f in dihedral_functions(7)
        if all((f[0] * b + f[1]) % 7 == a for b, a in zip(before, after))
    ]
    if not cands:
        return ToolResult(True, "inconsistent", details={
            "status": "inconsistent", "n_candidates": 0,
            "answer_candidates": [], "probe_state": None, "candidate_functions": [],
        })
    answers = tuple(sorted({(a * query + b) % 7 for a, b in cands}))
    if len(answers) == 1:
        return ToolResult(
            True, str(answers[0]), details={
                "status": "decided", "n_candidates": len(cands),
                "answer_candidates": list(answers), "probe_state": None,
                "candidate_functions": [list(f) for f in cands],
            },
        )
    probe = next((s for s in range(7) if s not in before and s != query), None)
    return ToolResult(
        True, "ambiguous:" + ",".join(map(str, answers)),
        details={
            "status": "ambiguous", "n_candidates": len(cands),
            "answer_candidates": list(answers), "probe_state": probe,
            "candidate_functions": [list(f) for f in cands],
        },
    )


def _permutation_candidate_tool(arguments: dict[str, Any]) -> ToolResult:
    from .permutation_evidence import analyze_partial_permutation
    st = analyze_partial_permutation(
        arguments["demo_before"], arguments["demo_after"],
        int(arguments["query"]), int(arguments["n_states"]),
    )
    return ToolResult(
        True, st.status,
        details={
            "status": st.status, "n_candidates": st.n_candidates,
            "answer_candidates": list(st.candidate_answers),
            "probe_state": st.probe_state,
        },
    )


class ToolSelector:
    """Deterministic mapping from an uncertainty context to a tool call."""

    KINDS = {
        "main_verification_failed": ("exact_task_solver", ("task", "prompt")),
        "main_answer_verification": ("exact_task_solver", ("task", "prompt")),
        "affine_partial": ("affine_candidate_search", ("demo_before", "demo_after", "query")),
        "dihedral_partial": ("dihedral_candidate_search", ("demo_before", "demo_after", "query")),
        "permutation_partial": ("permutation_candidate_search", ("n_states", "demo_before", "demo_after", "query")),
    }

    @classmethod
    def select(cls, kind: str, **arguments: Any) -> ToolCall:
        if kind not in cls.KINDS:
            raise KeyError(f"unknown tool-selection kind: {kind}")
        name, required = cls.KINDS[kind]
        missing = [key for key in required if key not in arguments]
        if missing:
            raise ValueError(f"missing tool arguments: {missing}")
        return ToolCall(name, {key: arguments[key] for key in required})


__all__ = [
    "ToolCall", "ToolResult", "ToolRegistry", "exact_task_solver",
    "build_default_registry", "ToolSelector",
]
