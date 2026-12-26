"""Second Korean task for HANGUL-CORE: three-position object moving.

The purpose is not merely to solve another puzzle.  It tests whether the same
symbolic reasoning cores and the same modular pipeline can be extended by
swapping the external Korean knowledge pack and its surface adapter.

Task semantics (reused from ``ecore_lite.korean_task.box_move``):

* a state is an ordering of 사과, 공, 열쇠 over positions 왼쪽, 가운데, 오른쪽;
* five operations are two cyclic shifts and three object swaps;
* the Korean thought exposes the full state after every operation, while the
  final answer is the object at the queried position.
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from .data import CoreSequence, pad_core_sequences
from .knowledge import (
    KnowledgePackError,
    OperationEntry,
    PromptParseError,
    StateEntry,
    SurfaceSpec,
)
from .orchestrator import SystemAnswer
from .verifier import VerificationReport


@dataclass(frozen=True)
class ParsedBoxPrompt:
    prompt: str
    start_state_id: int
    operation_ids: tuple[int, ...]
    expected_state_ids: tuple[int, ...]
    query_position_id: int
    query_position: str
    expected_answer: str
    raw_operation_matches: tuple[str, ...]
    style: str

    @property
    def length(self) -> int:
        return len(self.operation_ids)


@dataclass(frozen=True)
class BoxKnowledgePack:
    pack_id: str
    language: str
    task: str
    states: tuple[StateEntry, ...]
    operations: tuple[OperationEntry, ...]
    positions: tuple[str, ...]
    objects: tuple[str, ...]
    surface: SurfaceSpec = field(default_factory=SurfaceSpec)
    state_separator: str = ","
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task != "box_move":
            raise KnowledgePackError(f"expected task=box_move, got {self.task!r}")
        n_states = len(self.states)
        if tuple(s.id for s in self.states) != tuple(range(n_states)):
            raise KnowledgePackError("state ids must be contiguous from 0")
        if len(self.positions) != len(self.objects) or len(self.objects) < 1:
            raise KnowledgePackError("positions and objects must have the same nonzero length")
        if len(set(self.positions)) != len(self.positions):
            raise KnowledgePackError("positions must be unique")
        if len(set(self.objects)) != len(self.objects):
            raise KnowledgePackError("objects must be unique")
        expected_states = {
            self.state_separator.join(p) for p in itertools.permutations(self.objects)
        }
        if n_states != len(expected_states) or {s.name for s in self.states} != expected_states:
            raise KnowledgePackError(
                "states must enumerate every permutation of the object list exactly once"
            )
        state_names = [s.name.strip() for s in self.states]
        if len(set(state_names)) != n_states:
            raise KnowledgePackError("state names must be unique")
        if tuple(o.id for o in self.operations) != tuple(range(len(self.operations))):
            raise KnowledgePackError("operation ids must be contiguous from 0")
        alias_to_op: dict[str, int] = {}
        for op in self.operations:
            if len(op.transition) != n_states or sorted(op.transition) != list(range(n_states)):
                raise KnowledgePackError(
                    f"operation {op.id} transition must be a permutation of all states"
                )
            aliases = tuple(a.strip() for a in op.aliases if a.strip())
            if not aliases:
                raise KnowledgePackError(f"operation {op.id} needs aliases")
            for alias in aliases:
                if alias in alias_to_op and alias_to_op[alias] != op.id:
                    raise KnowledgePackError(f"duplicate alias across operations: {alias!r}")
                alias_to_op[alias] = op.id
        object.__setattr__(self, "_state_to_id", {s.name.strip(): s.id for s in self.states})
        object.__setattr__(self, "_alias_to_op", alias_to_op)
        object.__setattr__(
            self,
            "_alias_pattern",
            re.compile(
                "|".join(
                    map(re.escape, sorted(alias_to_op, key=lambda a: (-len(a), a)))
                )
            ),
        )
        object.__setattr__(
            self,
            "_object_pattern",
            re.compile(
                "|".join(map(re.escape, sorted(self.objects, key=lambda s: (-len(s), s))))
            ),
        )
        object.__setattr__(
            self,
            "_position_pattern",
            re.compile(
                "|".join(
                    map(re.escape, sorted(self.positions, key=lambda s: (-len(s), s)))
                )
            ),
        )

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_operations(self) -> int:
        return len(self.operations)

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.states)

    def _normalize_state_name(self, text: str) -> str:
        return self.state_separator.join(
            part.strip() for part in text.strip().split(self.state_separator)
        )

    def state_id(self, name: str) -> int:
        key = self._normalize_state_name(name)
        try:
            return self._state_to_id[key]  # type: ignore[attr-defined]
        except KeyError as exc:
            raise KeyError(f"unknown Korean box state: {name!r}") from exc

    def state_name(self, state_id: int) -> str:
        state_id = int(state_id)
        if not 0 <= state_id < self.n_states:
            raise IndexError(f"state id out of range: {state_id}")
        return self.states[state_id].name

    def state_objects(self, state_id: int) -> tuple[str, ...]:
        return tuple(self.state_name(state_id).split(self.state_separator))

    def operation_id(self, name_or_alias: str) -> int:
        key = name_or_alias.strip()
        if key in self._alias_to_op:  # type: ignore[attr-defined]
            return int(self._alias_to_op[key])  # type: ignore[attr-defined]
        for op in self.operations:
            if key == op.name:
                return op.id
        raise KeyError(f"unknown Korean box operation: {name_or_alias!r}")

    def apply_operation(self, state_id: int, operation_id: int) -> int:
        if not 0 <= int(state_id) < self.n_states:
            raise IndexError(f"state id out of range: {state_id}")
        if not 0 <= int(operation_id) < self.n_operations:
            raise IndexError(f"operation id out of range: {operation_id}")
        return int(self.operations[int(operation_id)].transition[int(state_id)])

    def apply_sequence(self, start_state_id: int, operation_ids: Sequence[int]) -> tuple[int, ...]:
        state = int(start_state_id)
        trace = [state]
        for op in operation_ids:
            state = self.apply_operation(state, op)
            trace.append(state)
        return tuple(trace)

    def answer_for_state(self, state_id: int, query_position_id: int) -> str:
        query_position_id = int(query_position_id)
        if not 0 <= query_position_id < len(self.positions):
            raise IndexError(f"query position id out of range: {query_position_id}")
        return self.state_objects(state_id)[query_position_id]

    def _parse_start(self, prompt: str) -> int:
        compact = re.search(r"(?m)^\s*시작\s*:\s*(?P<state>[^\n]+)$", prompt)
        if compact is not None:
            raw = compact.group("state").strip()
            try:
                return self.state_id(raw)
            except KeyError as exc:
                raise PromptParseError(f"unknown start state in prompt: {raw!r}") from exc
        natural_line = next(
            (line for line in prompt.splitlines() if line.strip().startswith("처음에는")),
            None,
        )
        if natural_line is None:
            raise PromptParseError("box prompt has no '시작:' or '처음에는' start-state line")
        found = self._object_pattern.findall(natural_line)  # type: ignore[attr-defined]
        if len(found) != len(self.objects):
            raise PromptParseError(
                f"natural box start line yielded {len(found)} objects, expected {len(self.objects)}"
            )
        try:
            return self.state_id(self.state_separator.join(found))
        except KeyError as exc:
            raise PromptParseError(f"invalid box start state: {found!r}") from exc

    def parse_box_prompt(self, prompt: str) -> ParsedBoxPrompt:
        if not isinstance(prompt, str) or not prompt.strip():
            raise PromptParseError("prompt must be a non-empty Korean string")
        start_state_id = self._parse_start(prompt)
        matches = list(self._alias_pattern.finditer(prompt))  # type: ignore[attr-defined]
        if not matches:
            raise PromptParseError("no known Korean box operation phrase found in prompt")
        op_ids = tuple(int(self._alias_to_op[m.group(0)]) for m in matches)  # type: ignore[attr-defined]
        raw_matches = tuple(m.group(0) for m in matches)
        query_matches = list(
            re.finditer(
                r"(?:마지막으로\s*|묻기\s*:\s*)(?P<pos>"
                + self._position_pattern.pattern  # type: ignore[attr-defined]
                + r")",
                prompt,
            )
        )
        if not query_matches:
            raise PromptParseError("box prompt has no Korean query position phrase")
        query_position = query_matches[-1].group("pos")
        query_position_id = self.positions.index(query_position)
        expected = self.apply_sequence(start_state_id, op_ids)
        expected_answer = self.answer_for_state(expected[-1], query_position_id)
        style = "compact" if re.search(r"(?m)^\s*규칙\s*:", prompt) else "natural"
        return ParsedBoxPrompt(
            prompt=prompt,
            start_state_id=start_state_id,
            operation_ids=op_ids,
            expected_state_ids=expected,
            query_position_id=query_position_id,
            query_position=query_position,
            expected_answer=expected_answer,
            raw_operation_matches=raw_matches,
            style=style,
        )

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
            "answer_spec": {
                "mode": "query_object",
                "positions": list(self.positions),
                "objects": list(self.objects),
                "state_separator": self.state_separator,
                "initial_state_order": "left_to_right_positions",
            },
            "provenance": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BoxKnowledgePack":
        try:
            answer_spec = raw["answer_spec"]
            return cls(
                pack_id=str(raw["pack_id"]),
                language=str(raw.get("language", "ko")),
                task=str(raw.get("task", "box_move")),
                states=tuple(
                    StateEntry(id=int(s["id"]), name=str(s["name"])) for s in raw["states"]
                ),
                operations=tuple(
                    OperationEntry(
                        id=int(o["id"]),
                        name=str(o["name"]),
                        aliases=tuple(str(a) for a in o["aliases"]),
                        transition=tuple(int(v) for v in o["transition"]),
                        meaning=str(o.get("meaning", "")),
                    )
                    for o in raw["operations"]
                ),
                positions=tuple(str(x) for x in answer_spec["positions"]),
                objects=tuple(str(x) for x in answer_spec["objects"]),
                surface=SurfaceSpec(
                    **{
                        key: str(raw.get("surface", {}).get(key, default))
                        for key, default in (
                            ("thought_open", "<생각>"),
                            ("thought_close", "</생각>"),
                            ("arrow", "→"),
                            ("answer_open", "<답>"),
                            ("answer_close", "</답>"),
                        )
                    }
                ),
                state_separator=str(answer_spec.get("state_separator", ",")),
                description=str(raw.get("description", "")),
                metadata=dict(raw.get("provenance", {})),
            )
        except KeyError as exc:
            raise KnowledgePackError(f"missing required box knowledge key: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise KnowledgePackError(f"invalid box knowledge pack: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> "BoxKnowledgePack":
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KnowledgePackError(f"cannot read box knowledge pack {path}: {exc}") from exc
        return cls.from_dict(raw)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path


def load_box_knowledge(path: str | Path) -> BoxKnowledgePack:
    return BoxKnowledgePack.load(path)


@dataclass(frozen=True)
class RealizedBoxTrace:
    state_ids: tuple[int, ...]
    thought: str
    answer: str
    completion: str


class BoxTraceRealizer:
    def __init__(self, knowledge: BoxKnowledgePack):
        self.knowledge = knowledge

    def realize(
        self, state_ids: Sequence[int], query_position_id: int
    ) -> RealizedBoxTrace:
        ids = tuple(int(i) for i in state_ids)
        if not ids:
            raise ValueError("state_ids must not be empty")
        names = tuple(self.knowledge.state_name(i) for i in ids)
        surface = self.knowledge.surface
        thought = surface.arrow.join(names)
        answer = self.knowledge.answer_for_state(ids[-1], query_position_id)
        completion = (
            f"{surface.thought_open}{thought}{surface.thought_close}"
            f"{surface.answer_open}{answer}{surface.answer_close}"
        )
        return RealizedBoxTrace(ids, thought, answer, completion)


class BoxTraceVerifier:
    def __init__(self, knowledge: BoxKnowledgePack):
        self.knowledge = knowledge
        s = knowledge.surface
        self._envelope = re.compile(
            "^"
            + re.escape(s.thought_open)
            + r"(?P<thought>.*?)"
            + re.escape(s.thought_close)
            + re.escape(s.answer_open)
            + r"(?P<answer>.*?)"
            + re.escape(s.answer_close)
            + "$",
            re.DOTALL,
        )

    def verify(self, prompt: str, completion: str) -> VerificationReport:
        issues: list[str] = []
        try:
            parsed_prompt = self.knowledge.parse_box_prompt(prompt)
        except PromptParseError as exc:
            return VerificationReport(
                False, False, False, False, False, False, None, (), "", (), (f"prompt_parse: {exc}",)
            )
        expected = parsed_prompt.expected_state_ids
        if not isinstance(completion, str):
            return VerificationReport(
                False, False, True, False, False, False, None, (), "", expected,
                ("completion is not a string",),
            )
        match = self._envelope.fullmatch(completion.strip())
        if match is None:
            return VerificationReport(
                False, False, True, False, False, False, None, (), "", expected,
                ("completion does not match the Korean thought/answer envelope",),
            )
        arrow = self.knowledge.surface.arrow
        raw_states = tuple(part.strip() for part in match.group("thought").split(arrow))
        if not raw_states or any(not p for p in raw_states):
            return VerificationReport(
                False, False, True, False, False, False, None, (), "", expected,
                ("thought must contain non-empty arrow-separated states",),
            )
        try:
            parsed_ids = tuple(self.knowledge.state_id(p) for p in raw_states)
        except KeyError as exc:
            return VerificationReport(
                False, False, True, False, False, False, None, (), "", expected,
                (f"unknown box state in thought: {exc}",),
            )
        parsed_answer = match.group("answer").strip()
        first_error: Optional[int] = None
        if not parsed_answer:
            issues.append("answer must be non-empty")
        if len(parsed_ids) != len(expected):
            first_error = min(len(parsed_ids), len(expected))
            issues.append(
                f"thought has {len(parsed_ids)} states, expected {len(expected)}"
            )
        else:
            for idx, (got, want) in enumerate(zip(parsed_ids, expected)):
                if got != want:
                    if first_error is None:
                        first_error = idx
                    issues.append(
                        f"state {idx}: thought {self.knowledge.state_name(got)!r} != "
                        f"rule-derived {self.knowledge.state_name(want)!r}"
                    )
        transitions_ok = first_error is None and len(parsed_ids) == len(expected)
        expected_answer = parsed_prompt.expected_answer
        answer_ok = parsed_answer == expected_answer
        answer_matches_last = bool(parsed_ids) and parsed_answer == self.knowledge.answer_for_state(
            parsed_ids[-1], parsed_prompt.query_position_id
        )
        if not answer_ok:
            issues.append(f"answer {parsed_answer!r} != knowledge-derived {expected_answer!r}")
        ok = bool(transitions_ok and answer_ok and len(parsed_ids) == len(expected))
        return VerificationReport(
            ok=ok,
            format_ok=True,
            prompt_parse_ok=True,
            transitions_ok=transitions_ok,
            answer_ok=answer_ok,
            answer_matches_last_thought=answer_matches_last,
            first_transition_error_index=first_error,
            parsed_state_ids=parsed_ids,
            parsed_answer=parsed_answer,
            expected_state_ids=expected,
            issues=tuple(issues),
        )


class BoxCoreSystem:
    """Same compositional pattern as HangulCoreSystem, for box_move."""

    def __init__(self, knowledge: BoxKnowledgePack, core, *, device: str | torch.device = "cpu"):
        self.knowledge = knowledge
        self.core = core.to(device)
        self.device = torch.device(device)
        self.realizer = BoxTraceRealizer(knowledge)
        self.verifier = BoxTraceVerifier(knowledge)

    def _predict_after(self, sequences: Sequence[CoreSequence]) -> list[tuple[int, ...]]:
        batch = pad_core_sequences(sequences)
        starts = batch["start_state"].to(self.device)
        ops = batch["op_ids"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        self.core.eval()
        with torch.inference_mode():
            pred = self.core(starts, ops, lengths).argmax(-1).cpu()
        return [tuple(int(v) for v in pred[row, : seq.length].tolist()) for row, seq in enumerate(sequences)]

    def _answer_from_parsed(self, prompt: str, parsed: ParsedBoxPrompt, after: tuple[int, ...]) -> SystemAnswer:
        ids = (parsed.start_state_id,) + after
        realized = self.realizer.realize(ids, parsed.query_position_id)
        report = self.verifier.verify(prompt, realized.completion)
        return SystemAnswer(
            prompt=prompt,
            parsed=parsed,  # type: ignore[arg-type]
            predicted_state_ids=ids,
            thought=realized.thought,
            answer=realized.answer,
            completion=realized.completion,
            verification=report,
        )

    def answer(self, prompt: str) -> SystemAnswer:
        parsed = self.knowledge.parse_box_prompt(prompt)
        seq = CoreSequence(parsed.start_state_id, parsed.operation_ids, parsed.expected_state_ids[1:])
        after = self._predict_after([seq])[0]
        return self._answer_from_parsed(prompt, parsed, after)

    def answer_batch(self, prompts: Sequence[str]) -> list[SystemAnswer]:
        parsed_prompts = [self.knowledge.parse_box_prompt(p) for p in prompts]
        seqs = [
            CoreSequence(p.start_state_id, p.operation_ids, p.expected_state_ids[1:])
            for p in parsed_prompts
        ]
        preds = self._predict_after(seqs)
        return [
            self._answer_from_parsed(prompt, parsed, after)
            for prompt, parsed, after in zip(prompts, parsed_prompts, preds)
        ]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        knowledge_path: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> "BoxCoreSystem":
        from .cores import build_core

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        knowledge = (
            load_box_knowledge(knowledge_path)
            if knowledge_path is not None
            else load_box_knowledge(payload["knowledge_path"])
        )
        core = build_core(
            cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
            **dict(cfg.get("model_kwargs", {})),
        )
        core.load_state_dict(payload["state_dict"], strict=True)
        return cls(knowledge, core, device=device)


__all__ = [
    "ParsedBoxPrompt",
    "BoxKnowledgePack",
    "load_box_knowledge",
    "RealizedBoxTrace",
    "BoxTraceRealizer",
    "BoxTraceVerifier",
    "BoxCoreSystem",
]
