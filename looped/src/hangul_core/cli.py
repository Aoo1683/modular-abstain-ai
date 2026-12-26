"""Command-line interface for the HANGUL-CORE modular prototypes.

Example:
    python -m hangul_core.cli --checkpoint results/hangul_core/e1_modular/gru_seed0.pt \
        --prompt $'시작: 빨강\\n규칙: 다음 색, 빨강↔파랑\\n마지막 색은?\\n'

The prompt is Korean; the emitted thought and answer are Korean; verification
uses the external knowledge pack rather than any hidden gold label.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .task_registry import system_from_checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("results/hangul_core/e1_modular/gru_seed0.pt"),
    )
    parser.add_argument("--knowledge", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read()
    if not prompt.strip():
        print("한국어 프롬프트가 비어 있습니다.", file=sys.stderr)
        return 2
    try:
        _task, system = system_from_checkpoint(
            args.checkpoint, args.knowledge, device=args.device
        )
    except Exception as exc:
        print(f"체크포인트 또는 지식 팩을 읽지 못했습니다: {exc}", file=sys.stderr)
        return 2
    answer = system.answer(prompt)
    if args.json:
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"생각: {answer.thought}")
        print(f"답: {answer.answer}")
        print(f"완성: {answer.completion}")
        print(f"검증: {'통과' if answer.ok else '실패'}")
        if not answer.ok:
            print("문제: " + " | ".join(answer.verification.issues))
    return 0 if answer.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
