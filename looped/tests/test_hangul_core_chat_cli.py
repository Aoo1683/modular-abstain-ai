from io import StringIO

from hangul_core.chat_cli import DEMO_MESSAGES, run_cli
from hangul_core.dialogue import DialogueTurn
from hangul_core.tools import ToolCall


class _DummyManager:
    def __init__(self):
        self.calls = []

    def handle(self, text):
        self.calls.append(text)
        return DialogueTurn("help", f"테스트응답:{text}")


def test_run_cli_prints_replies_and_stops_on_exit():
    dummy = _DummyManager()
    out = StringIO()
    run_cli(dummy, in_stream=["도와줘", "종료", "이건 처리되면 안 된다"], out_stream=out, show_banner=False)
    assert dummy.calls == ["도와줘"]
    assert "테스트응답:도와줘" in out.getvalue()
    assert "이건 처리되면 안 된다" not in out.getvalue()
    assert DEMO_MESSAGES[-1] == "종료"


def test_run_cli_prints_tool_call_line_when_present():
    class _ToolManager:
        def __init__(self):
            self.last_tool_call = ToolCall("exact_task_solver", {"task": "bracket_depth", "prompt": "x"})

        def handle(self, text):
            return DialogueTurn("tool_answer", "도구로 계산했습니다.", task="bracket_depth", answer="깊이15", ok=True)

    out = StringIO()
    run_cli(_ToolManager(), in_stream=["x"], out_stream=out, show_banner=False)
    text = out.getvalue()
    assert "도구 호출:" in text and "exact_task_solver" in text
    assert "도구로 계산했습니다." in text
