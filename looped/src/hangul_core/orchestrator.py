"""Composition layer for the modular Korean thinking system.

Flow for one Korean prompt:

    Korean prompt
      -> KoreanKnowledgePack.parse_color_prompt  (grounding / knowledge layer)
      -> ReasoningCore                             (learned state transition core)
      -> KoreanTraceRealizer                       (Korean thought+answer)
      -> KoreanTraceVerifier                       (rule-grounded check)

Every boundary is explicit and replaceable: a new core, a different knowledge
pack or a learned Korean parser can be swapped without changing the others.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from .cores import build_core
from .data import CoreSequence, pad_core_sequences
from .knowledge import (
    KoreanKnowledgePack,
    ParsedColorPrompt,
    load_knowledge,
)
from .realizer import KoreanTraceRealizer
from .verifier import KoreanTraceVerifier, VerificationReport


@dataclass(frozen=True)
class SystemAnswer:
    prompt: str
    parsed: ParsedColorPrompt
    predicted_state_ids: tuple[int, ...]  # includes start state
    thought: str
    answer: str
    completion: str
    verification: VerificationReport

    @property
    def ok(self) -> bool:
        return bool(self.verification.ok)

    def to_dict(self, include_prompt: bool = True) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "predicted_state_ids": list(self.predicted_state_ids),
            "thought": self.thought,
            "answer": self.answer,
            "completion": self.completion,
            "verification": self.verification.to_dict(),
        }
        if include_prompt:
            raw["prompt"] = self.prompt
        return raw


class HangulCoreSystem:
    def __init__(
        self,
        knowledge: KoreanKnowledgePack,
        core: torch.nn.Module,
        *,
        device: str | torch.device = "cpu",
    ):
        self.knowledge = knowledge
        self.core = core.to(device)
        self.device = torch.device(device)
        self.realizer = KoreanTraceRealizer(knowledge)
        self.verifier = KoreanTraceVerifier(knowledge)

    def _predict_after(
        self, sequences: Sequence[CoreSequence]
    ) -> list[tuple[int, ...]]:
        batch = pad_core_sequences(sequences)
        starts = batch["start_state"].to(self.device)
        ops = batch["op_ids"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        self.core.eval()
        with torch.inference_mode():
            logits = self.core(starts, ops, lengths)
            pred = logits.argmax(dim=-1).detach().cpu()
        result: list[tuple[int, ...]] = []
        for row, seq in enumerate(sequences):
            result.append(tuple(int(v) for v in pred[row, : seq.length].tolist()))
        return result

    def answer(self, prompt: str) -> SystemAnswer:
        parsed = self.knowledge.parse_color_prompt(prompt)
        seq = CoreSequence(
            start_state=parsed.start_state_id,
            operation_ids=parsed.operation_ids,
            state_after=parsed.expected_state_ids[1:],  # target ignored at inference
        )
        after = self._predict_after([seq])[0]
        state_ids = (parsed.start_state_id,) + after
        realized = self.realizer.realize(state_ids)
        report = self.verifier.verify(prompt, realized.completion)
        return SystemAnswer(
            prompt=prompt,
            parsed=parsed,
            predicted_state_ids=state_ids,
            thought=realized.thought,
            answer=realized.answer,
            completion=realized.completion,
            verification=report,
        )

    def answer_batch(self, prompts: Sequence[str]) -> list[SystemAnswer]:
        """Ground prompts, run one core batch, then realize/verify all rows."""
        parsed_prompts = [self.knowledge.parse_color_prompt(p) for p in prompts]
        seqs: list[CoreSequence] = []
        for parsed in parsed_prompts:
            seq = CoreSequence(
                start_state=parsed.start_state_id,
                operation_ids=parsed.operation_ids,
                state_after=parsed.expected_state_ids[1:],
            )
            seqs.append(seq)
        predictions = self._predict_after(seqs)
        answers: list[SystemAnswer] = []
        for prompt, parsed, after in zip(prompts, parsed_prompts, predictions):
            ids = (parsed.start_state_id,) + after
            realized = self.realizer.realize(ids)
            report = self.verifier.verify(prompt, realized.completion)
            answers.append(
                SystemAnswer(
                    prompt=prompt,
                    parsed=parsed,
                    predicted_state_ids=ids,
                    thought=realized.thought,
                    answer=realized.answer,
                    completion=realized.completion,
                    verification=report,
                )
            )
        return answers

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        knowledge_path: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> "HangulCoreSystem":
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = payload["config"]
        knowledge = (
            load_knowledge(knowledge_path)
            if knowledge_path is not None
            else load_knowledge(payload["knowledge_path"])
        )
        core = build_core(
            config["core_type"],
            int(config["n_states"]),
            int(config["n_operations"]),
            **dict(config.get("model_kwargs", {})),
        )
        core.load_state_dict(payload["state_dict"], strict=True)
        return cls(knowledge, core, device=device)


__all__ = ["SystemAnswer", "HangulCoreSystem"]
