"""Runtime for E-CoRe-4B.

Base: Qwen/Qwen3.5-4B (4.66B total parameters, Apache-2.0).

The E-CoRe layer implemented here uses the parts that survived the project's
small-scale falsification work:

* token-level recurrence already present in the Qwen3.5 hybrid backbone
  (Gated DeltaNet layers);
* K-candidate hypothesis search;
* a verification gate limited to well-formed numeric answers;
* adaptive stopping when two candidates agree.

It is deliberately *not* claimed to implement learned energy search, the
three-level CMS, or self-improvement.  No weights are modified.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Solve the user's problem with "
    "concise, correct reasoning, then finish with a single line exactly of "
    "the form 'Final answer: <number>'."
)


def normalize_number(raw: str) -> Optional[str]:
    """Canonicalise a decimal integer/float string; fractions are kept."""
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    if "/" in s and re.fullmatch(r"-?\d+\s*/\s*\d+", s):
        return re.sub(r"\s+", "", s)
    try:
        d = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return None
    n = d.normalize()
    text = format(n, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?")


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract a final numeric answer, preferring an explicit final-answer line."""
    # Qwen3.5's thinking appears before </think>; final answer usually follows.
    after_think = text.split("</think>")[-1] if "</think>" in text else text
    markers = re.findall(
        r"final\s+answer\s*(?:is|:|=|-)?\s*([^\n]+)",
        after_think,
        flags=re.IGNORECASE,
    )
    if markers:
        nums = _NUM_RE.findall(markers[-1])
        if nums:
            return normalize_number(nums[-1])
    # Fall back to the last number in the final (post-thinking) response.
    nums = _NUM_RE.findall(after_think)
    if nums:
        return normalize_number(nums[-1])
    nums = _NUM_RE.findall(text)
    if nums:
        return normalize_number(nums[-1])
    return None


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    new_tokens: int
    elapsed_s: float
    error: Optional[str] = None


@dataclass
class SolveResult:
    answer: Optional[str]
    candidates: list[dict] = field(default_factory=list)
    generated: int = 0
    total_new_tokens: int = 0
    elapsed_s: float = 0.0
    stop_reason: str = ""


class ECoRe4B:
    def __init__(
        self,
        model_path: str = r"C:\looped\models\Qwen3.5-4B",
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
    ):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            attn_implementation=attn_implementation,
            low_cpu_mem_usage=True,
        )
        self.model.to(device)
        self.model.eval()
        self.device = torch.device(device)

    def _prompt(self, question: str, enable_thinking: bool) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    @torch.inference_mode()
    def generate_single(
        self,
        question: str,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 20,
        enable_thinking: bool = True,
        seed: Optional[int] = None,
    ) -> Generation:
        if seed is not None:
            torch.manual_seed(seed)
        prompt = self._prompt(question, enable_thinking)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            # Qwen3.5 tokenizer eos is <|im_end|>; config text eos differs.
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs.update(
                temperature=temperature, top_p=top_p, top_k=top_k
            )
        t0 = time.time()
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        new = out[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        return Generation(
            text=text,
            prompt_tokens=int(input_ids.shape[1]),
            new_tokens=int(new.shape[0]),
            elapsed_s=time.time() - t0,
        )

    def solve(
        self,
        question: str,
        *,
        k: int = 3,
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 20,
        enable_thinking: bool = True,
        adaptive: bool = True,
        seed: int = 0,
    ) -> SolveResult:
        """Adaptive numeric self-consistency with a format-level verifier."""
        candidates: list[dict] = []
        t0 = time.time()
        total_tokens = 0
        for i in range(k):
            g = self.generate_single(
                question,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_thinking=enable_thinking,
                seed=seed + i,
            )
            ans = extract_numeric_answer(g.text)
            total_tokens += g.new_tokens
            candidates.append(
                {
                    "seed": seed + i,
                    "answer": ans,
                    "text": g.text,
                    "new_tokens": g.new_tokens,
                    "elapsed_s": g.elapsed_s,
                }
            )
            valid = [c["answer"] for c in candidates if c["answer"] is not None]
            counts = Counter(valid)
            if adaptive and len(candidates) >= 2 and counts:
                top, n = counts.most_common(1)[0]
                if n >= 2 and n / len(candidates) >= 0.5:
                    break
        valid = [c["answer"] for c in candidates if c["answer"] is not None]
        if valid:
            counts = Counter(valid)
            # Counter preserves first-seen order for ties.
            answer = counts.most_common(1)[0][0]
        else:
            answer = None
        return SolveResult(
            answer=answer,
            candidates=candidates,
            generated=len(candidates),
            total_new_tokens=total_tokens,
            elapsed_s=time.time() - t0,
            stop_reason="agreement" if len(candidates) < k else "budget",
        )
