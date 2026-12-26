"""E40: small interactive Korean CLI for the unified HANGUL-CORE dialogue."""
from __future__ import annotations

import json
import sys
from typing import Iterable, TextIO

from .unified_dialogue import UnifiedDialogueManager


DEMO_MESSAGES = [
    "도와줘",
    "색 규칙 문제 내줘",
    "모르겠어",
    (
        "상태 수: 5\n규칙을 예시로 알려줄게.\n"
        "예시: 빨강→노랑, 파랑→보라, 노랑→빨강\n질문: 보라 다음은?"
    ),
    "초록→초록",
    "초기화",
    "종료",
]


def run_cli(
    manager=None, *, in_stream: Iterable[str] | None = None,
    out_stream: TextIO | None = None, show_banner: bool = True,
) -> None:
    out = out_stream or sys.stdout
    manager = manager or UnifiedDialogueManager.from_default_checkpoints()
    if show_banner:
        print("HANGUL-CORE 한국어 대화 실험 모델", file=out)
        print("'도와줘'로 도움말, '종료'로 끝냅니다.", file=out)
    stream = in_stream if in_stream is not None else sys.stdin
    if in_stream is None:
        # input() keeps the terminal prompt readable for interactive use.
        def _iterator():
            while True:
                try:
                    yield input("나: ")
                except (EOFError, KeyboardInterrupt):
                    return
        stream = _iterator()
    for raw in stream:
        line = raw.rstrip("\r\n")
        if line.strip().lower() in {"종료", "quit", "exit"}:
            break
        turn = manager.handle(line)
        call = getattr(manager, "last_tool_call", None)
        if call is not None:
            print("도구 호출: " + json.dumps(call.to_dict(), ensure_ascii=False), file=out)
        print("모델: " + turn.reply, file=out)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    manager = UnifiedDialogueManager.from_default_checkpoints()
    if "--demo" in args:
        print("HANGUL-CORE --demo (스크립트 한국어 대화)", flush=True)
        run_cli(manager, in_stream=iter(DEMO_MESSAGES))
        return 0
    run_cli(manager)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run_cli", "main", "DEMO_MESSAGES"]
