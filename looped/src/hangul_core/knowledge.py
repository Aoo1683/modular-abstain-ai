"""External Korean knowledge layer for HANGUL-CORE.

The reasoning core never stores Korean strings or a rule table in its weights:
it receives state/operation integer ids and predicts state ids.  This module
maps Korean surfaces to those ids, exposes the rule transition table for
training-target generation and verification, and formats canonical Korean
surface strings.  A knowledge pack is ordinary JSON and can be replaced or
edited without touching a core checkpoint.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


class KnowledgePackError(ValueError):
    """Raised when a knowledge pack is malformed or internally inconsistent."""


class PromptParseError(ValueError):
    """Raised when a Korean prompt cannot be grounded by the knowledge pack."""


@dataclass(frozen=True)
class StateEntry:
    id: int
    name: str


@dataclass(frozen=True)
class OperationEntry:
    id: int
    name: str
    aliases: tuple[str, ...]
    transition: tuple[int, ...]
    meaning: str = ""


@dataclass(frozen=True)
class SurfaceSpec:
    thought_open: str = "<생각>"
    thought_close: str = "</생각>"
    arrow: str = "→"
    answer_open: str = "<답>"
    answer_close: str = "</답>"


@dataclass(frozen=True)
class ParsedColorPrompt:
    """A Korean prompt grounded to start state and operation symbols."""

    prompt: str
    start_state_id: int
    operation_ids: tuple[int, ...]
    expected_state_ids: tuple[int, ...]
    raw_operation_matches: tuple[str, ...]
    style: str

    @property
    def length(self) -> int:
        return len(self.operation_ids)

    @property
    def expected_answer_state_id(self) -> int:
        return self.expected_state_ids[-1]


@dataclass(frozen=True)
class KoreanKnowledgePack:
    """A small, explicit Korean knowledge/lexicon pack.

    The transition tuple for an operation is indexed by current state id:
    ``new_state = transition[current_state]``.  Color/branch/number packs must
    use bijections; the bracket-depth pack intentionally permits non-bijective
    transitions into an absorbing error state.  All targets are still checked
    for range, making the pack auditable.
    """

    pack_id: str
    language: str
    task: str
    states: tuple[StateEntry, ...]
    operations: tuple[OperationEntry, ...]
    surface: SurfaceSpec = field(default_factory=SurfaceSpec)
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pack_id:
            raise KnowledgePackError("pack_id must be non-empty")
        if self.task not in ("color_rewrite", "color_branch", "number_mod10", "bracket_depth"):
            raise KnowledgePackError(
                "this state-machine pack supports color_rewrite/color_branch/number_mod10/bracket_depth only, "
                f"got {self.task!r}"
            )
        n_states = len(self.states)
        if n_states < 1:
            raise KnowledgePackError("at least one state is required")
        if tuple(s.id for s in self.states) != tuple(range(n_states)):
            raise KnowledgePackError("state ids must be contiguous starting at 0")
        state_names = [s.name.strip() for s in self.states]
        if any(not name for name in state_names):
            raise KnowledgePackError("state names must be non-empty")
        if len(set(state_names)) != n_states:
            raise KnowledgePackError("state names must be unique")
        if tuple(o.id for o in self.operations) != tuple(range(len(self.operations))):
            raise KnowledgePackError("operation ids must be contiguous starting at 0")
        if not self.operations:
            raise KnowledgePackError("at least one operation is required")

        alias_to_op: dict[str, int] = {}
        for op in self.operations:
            if len(op.transition) != n_states:
                raise KnowledgePackError(
                    f"operation {op.id} transition has length {len(op.transition)}, expected {n_states}"
                )
            if any(not 0 <= int(v) < n_states for v in op.transition):
                raise KnowledgePackError(f"operation {op.id} transition target out of range")
            if self.task != "bracket_depth" and sorted(op.transition) != list(range(n_states)):
                raise KnowledgePackError(
                    f"operation {op.id} must be a permutation of state ids"
                )
            aliases = tuple(a.strip() for a in op.aliases if a.strip())
            if not aliases:
                raise KnowledgePackError(f"operation {op.id} needs at least one alias")
            for alias in aliases:
                previous = alias_to_op.get(alias)
                if previous is not None and previous != op.id:
                    raise KnowledgePackError(
                        f"alias {alias!r} is shared by operations {previous} and {op.id}"
                    )
                alias_to_op[alias] = op.id
        if not alias_to_op:
            raise KnowledgePackError("no operation aliases")
        object.__setattr__(self, "_state_name_to_id", {s.name.strip(): s.id for s in self.states})
        object.__setattr__(self, "_alias_to_op", alias_to_op)
        ordered_aliases = tuple(sorted(alias_to_op, key=lambda a: (-len(a), a)))
        object.__setattr__(self, "_alias_pattern", re.compile("|".join(map(re.escape, ordered_aliases))))
        pattern_names = "|".join(map(re.escape, sorted(state_names, key=lambda s: (-len(s), s))))
        object.__setattr__(
            self,
            "_start_pattern",
            re.compile(rf"시작[^\n]*?(?P<state>{pattern_names})"),
        )
        object.__setattr__(
            self, "_state_pattern", re.compile(pattern_names)
        )

    # -- vocabulary -----------------------------------------------------------------
    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_operations(self) -> int:
        return len(self.operations)

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.states)

    @property
    def operation_names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.operations)

    def state_id(self, name: str) -> int:
        try:
            return self._state_name_to_id[name.strip()]  # type: ignore[attr-defined]
        except KeyError as exc:
            raise KeyError(f"unknown Korean state name: {name!r}") from exc

    def state_name(self, state_id: int) -> str:
        state_id = int(state_id)
        if not 0 <= state_id < self.n_states:
            raise IndexError(f"state id out of range: {state_id}")
        return self.states[state_id].name

    def operation_id(self, name_or_alias: str) -> int:
        key = name_or_alias.strip()
        if key in self._alias_to_op:  # type: ignore[attr-defined]
            return int(self._alias_to_op[key])  # type: ignore[attr-defined]
        for op in self.operations:
            if key == op.name:
                return op.id
        raise KeyError(f"unknown Korean operation: {name_or_alias!r}")

    # -- semantics ------------------------------------------------------------------
    def apply_operation(self, state_id: int, operation_id: int) -> int:
        if not 0 <= int(state_id) < self.n_states:
            raise IndexError(f"state id out of range: {state_id}")
        if not 0 <= int(operation_id) < self.n_operations:
            raise IndexError(f"operation id out of range: {operation_id}")
        return int(self.operations[int(operation_id)].transition[int(state_id)])

    def apply_sequence(
        self, start_state_id: int, operation_ids: Sequence[int]
    ) -> tuple[int, ...]:
        state = int(start_state_id)
        trace = [state]
        for op in operation_ids:
            state = self.apply_operation(state, op)
            trace.append(state)
        return tuple(trace)

    # -- Korean prompt grounding -----------------------------------------------------
    def parse_color_prompt(self, prompt: str) -> ParsedColorPrompt:
        """Ground a natural or compact Korean colour prompt to symbols.

        Both surface styles produced by the benchmark are supported:

        * natural: ``시작 색은 파랑이야. ... 파랑과 노랑을 맞바꿔.``
        * compact: ``시작: 파랑 ... 규칙: 파랑↔노랑 ...``

        Operation aliases are matched longest-first so ``다음 색으로`` is not
        mis-read as ``다음 색``.  This is a deterministic Korean lexical parser,
        not a learned language model; it is deliberately part of the external
        knowledge/language layer so the reasoning core only sees symbols.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise PromptParseError("prompt must be a non-empty Korean string")
        start_match = self._start_pattern.search(prompt)  # type: ignore[attr-defined]
        if start_match is not None:
            raw_state = start_match.group("state")
        else:
            fallback = self._state_pattern.search(prompt)  # type: ignore[attr-defined]
            if fallback is None:
                raise PromptParseError("no known Korean state name found in prompt")
            raw_state = fallback.group(0)
        try:
            start_state_id = self.state_id(raw_state)
        except KeyError as exc:
            raise PromptParseError(str(exc)) from exc

        matches = list(self._alias_pattern.finditer(prompt))  # type: ignore[attr-defined]
        if not matches:
            raise PromptParseError("no known Korean operation phrase found in prompt")
        op_ids: list[int] = []
        raw_matches: list[str] = []
        for match in matches:
            raw = match.group(0)
            op_ids.append(int(self._alias_to_op[raw]))  # type: ignore[attr-defined]
            raw_matches.append(raw)
        expected = self.apply_sequence(start_state_id, op_ids)
        style = "compact" if re.search(r"(^|\n)\s*규칙\s*:", prompt) else "natural"
        return ParsedColorPrompt(
            prompt=prompt,
            start_state_id=start_state_id,
            operation_ids=tuple(op_ids),
            expected_state_ids=expected,
            raw_operation_matches=tuple(raw_matches),
            style=style,
        )

    # -- serialization --------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "hangul_core.knowledge_pack.v1",
            "pack_id": self.pack_id,
            "language": self.language,
            "task": self.task,
            "description": self.description,
            "states": [{"id": s.id, "name": s.name} for s in self.states],
            "operations": [
                {
                    "id": o.id,
                    "name": o.name,
                    "aliases": list(o.aliases),
                    "transition": list(o.transition),
                    "meaning": o.meaning,
                }
                for o in self.operations
            ],
            "surface": {
                "thought_open": self.surface.thought_open,
                "thought_close": self.surface.thought_close,
                "arrow": self.surface.arrow,
                "answer_open": self.surface.answer_open,
                "answer_close": self.surface.answer_close,
            },
            "provenance": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "KoreanKnowledgePack":
        try:
            states = tuple(
                StateEntry(id=int(item["id"]), name=str(item["name"]))
                for item in raw["states"]
            )
            operations = tuple(
                OperationEntry(
                    id=int(item["id"]),
                    name=str(item["name"]),
                    aliases=tuple(str(a) for a in item["aliases"]),
                    transition=tuple(int(v) for v in item["transition"]),
                    meaning=str(item.get("meaning", "")),
                )
                for item in raw["operations"]
            )
            surface_raw = raw.get("surface", {})
            surface = SurfaceSpec(
                thought_open=str(surface_raw.get("thought_open", "<생각>")),
                thought_close=str(surface_raw.get("thought_close", "</생각>")),
                arrow=str(surface_raw.get("arrow", "→")),
                answer_open=str(surface_raw.get("answer_open", "<답>")),
                answer_close=str(surface_raw.get("answer_close", "</답>")),
            )
            return cls(
                pack_id=str(raw["pack_id"]),
                language=str(raw.get("language", "ko")),
                task=str(raw.get("task", "color_rewrite")),
                states=states,
                operations=operations,
                surface=surface,
                description=str(raw.get("description", "")),
                metadata=dict(raw.get("provenance", {})),
            )
        except KeyError as exc:
            raise KnowledgePackError(f"missing required knowledge-pack key: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise KnowledgePackError(f"invalid knowledge pack: {exc}") from exc

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "KoreanKnowledgePack":
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KnowledgePackError(f"cannot read knowledge pack {path}: {exc}") from exc
        return cls.from_dict(raw)


def load_knowledge(path: str | Path) -> KoreanKnowledgePack:
    return KoreanKnowledgePack.load(path)


__all__ = [
    "KnowledgePackError",
    "PromptParseError",
    "StateEntry",
    "OperationEntry",
    "SurfaceSpec",
    "ParsedColorPrompt",
    "KoreanKnowledgePack",
    "load_knowledge",
]
