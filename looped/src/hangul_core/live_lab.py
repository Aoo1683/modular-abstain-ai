"""Live CUI dashboard: watch the E60 atomic-program dialogue experiment run.

This is a visual-only front end. It re-runs a sample of the same experiment
with the same deterministic target setup; official results remain in the
separate summary JSON files.
"""
from __future__ import annotations

import argparse
import io
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


@dataclass
class LiveState:
    title: str = "HANGUL-CORE · LIVE LAB"
    experiment: str = "E60 원자 프로그램 반증 대화"
    detail: str = "AtomicProgramInducer · active falsification probe"
    stage: str = "준비 중"
    total: int = 0
    done: int = 0
    solved: int = 0
    abstained: int = 0
    promoted: int = 0
    probes: int = 0
    applied: int = 0
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    recent: list[tuple[str, str, str, str]] = field(default_factory=list)
    event_counts: Counter = field(default_factory=Counter)

    def note(self, row: tuple[str, str, str, str]) -> None:
        self.recent.append(row)
        del self.recent[:-8]


def _duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _progress_bar(done: int, total: int, width: int = 44) -> Text:
    frac = 1.0 if total <= 0 else max(0.0, min(1.0, done / total))
    filled = int(round(frac * width))
    bar = Text()
    bar.append("█" * filled, style="bold bright_cyan")
    bar.append("░" * (width - filled), style="gray35")
    bar.append(f"  {frac * 100:5.1f}%  {done}/{total}", style="bold white")
    return bar


def render_dashboard(state: LiveState):
    now = state.finished if state.finished is not None else time.monotonic()
    elapsed = now - state.started
    head = Panel(
        Text.assemble(
            (state.title, "bold bright_cyan"),
            ("\n", ""),
            (state.experiment, "bold white"),
            ("   ", ""),
            (state.detail, "dim"),
        ),
        border_style="bright_cyan",
        padding=(0, 1),
    )

    status_color = "bright_green" if state.stage == "완료" else "yellow"
    progress = Table.grid(expand=True, padding=(0, 1))
    progress.add_column(ratio=1)
    progress.add_column(justify="right", no_wrap=True)
    progress.add_row(
        Text.assemble(("상태  ", "dim"), (state.stage, f"bold {status_color}")),
        Text.assemble(("경과 ", "dim"), (_duration(elapsed), "bold white")),
    )
    progress.add_row(_progress_bar(state.done, state.total), "")

    metrics = Table.grid(expand=True, padding=(0, 2))
    for _ in range(5):
        metrics.add_column(justify="left")
    metrics.add_row(
        Text.assemble(("solved ", "dim"), (str(state.solved), "bold bright_green")),
        Text.assemble(("abstain ", "dim"), (str(state.abstained), "bold yellow")),
        Text.assemble(("promoted ", "dim"), (str(state.promoted), "bold bright_magenta")),
        Text.assemble(("probes ", "dim"), (str(state.probes), "bold bright_blue")),
        Text.assemble(("applied ", "dim"), (str(state.applied), "bold bright_green")),
    )

    recent = Table(title="최근 완료 타깃", box=None, show_lines=False, expand=True)
    recent.add_column("#", style="dim", no_wrap=True)
    recent.add_column("결과")
    recent.add_column("질문")
    recent.add_column("승격 도구", style="bright_magenta")
    for row in state.recent:
        recent.add_row(*row)
    if not state.recent:
        recent.add_row("…", "아직 없음", "", "")

    events = Table.grid(expand=True, padding=(0, 2))
    events.add_column()
    events.add_column()
    events.add_column()
    nums = (
        ("질문 제안", state.event_counts.get("program_query_proposal", 0), "bright_blue"),
        ("승격", state.event_counts.get("program_promotion", 0), "bright_magenta"),
        ("도구 적용", state.event_counts.get("induced_rule_application", 0), "bright_green"),
    )
    events.add_row(*[
        Text.assemble((label + " ", "dim"), (str(n), f"bold {color}"))
        for label, n, color in nums
    ])

    body = Group(
        head, progress, metrics, recent, events,
        Text("q 또는 Ctrl+C로 종료 · 이 화면은 실시간 시각화이며 공식 결과 JSON은 별도",
             style="dim"),
    )
    return Panel(body, border_style="gray35", padding=(0, 1))


def _keyboard_quit() -> bool:
    if os.name != "nt":
        return False
    try:
        import msvcrt
    except ImportError:
        return False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch.lower() == "q" or ch == "\x03":
            return True
    return False


def _run_e60(limit: int, pace: float, state: LiveState, on_update, should_stop):
    from .affine_dialogue import AFFINE_NAMES
    from .atomic_program_induction import AtomicProgramInducer
    from .program_dialogue import make_program_prompt
    from .unified_dialogue import UnifiedDialogueManager

    state.stage = "모델·프로그램 공간 준비 중…"
    on_update(state)
    ind = AtomicProgramInducer(max_depth=3)
    affine = {tuple((a * x + b) % 7 for x in range(7)) for a in range(7) for b in range(7)}
    non = [h for h in ind.hypotheses if h.values not in affine]
    rng = random.Random(58)
    targets = rng.sample(non, 700)[:limit]
    uid = UnifiedDialogueManager.from_default_checkpoints()
    state.stage = "실행 중"
    on_update(state)
    for ti, target in enumerate(targets):
        if should_stop():
            state.stage = "사용자 중지"
            break
        sr = random.Random(1000 + ti)
        obs = sr.sample(range(7), 2)
        q = sr.choice([x for x in range(7) if x not in obs])
        event_before = len(uid.tool_events)
        turn = uid.handle(make_program_prompt(obs, [target.values[x] for x in obs], q))
        steps = 0
        tool = "-"
        while turn.intent == "program_ambiguous" and steps < 8:
            x = uid.program.last_probe_state
            if x is None:
                break
            steps += 1
            turn = uid.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[target.values[x]]}")
        state.probes += steps
        if turn.intent == "program_solved":
            state.solved += 1
            tool = uid.program.last_promoted_name or "-"
            if tool != "-":
                state.promoted += 1
            row = (f"#{ti + 1:03d}", "solved", str(steps), tool)
        elif turn.intent == "program_abstain":
            state.abstained += 1
            row = (f"#{ti + 1:03d}", "abstain", str(steps), "-")
        else:
            row = (f"#{ti + 1:03d}", turn.intent, str(steps), "-")
        if turn.intent == "program_solved" and tool != "-" and state.applied < 40:
            q2 = (q + 1) % 7
            app = uid.handle(f"그 규칙으로 {AFFINE_NAMES[q2]} 다음은?")
            if app.intent == "induced_rule_applied" and app.answer == AFFINE_NAMES[target.values[q2]]:
                state.applied += 1
        for event in uid.tool_events[event_before:]:
            kind = event.get("kind")
            if kind:
                state.event_counts[kind] += 1
        state.done = ti + 1
        state.note(row)
        on_update(state)
        if pace:
            time.sleep(pace)
    if state.done == state.total:
        state.stage = "완료"
    state.finished = time.monotonic()
    on_update(state)
    return uid


def write_snapshot(state: LiveState, path: str | Path) -> None:
    buf = io.StringIO()
    con = Console(file=buf, width=118, color_system=None, highlight=False)
    con.print(render_dashboard(state))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(buf.getvalue(), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="HANGUL-CORE 실시간 CUI 실험 대시보드")
    parser.add_argument("--limit", type=int, default=200,
                        help="E60 700 타깃 중 앞에서 몇 개를 대화로 실행할지 (기본 200)")
    parser.add_argument("--pace", type=float, default=0.03,
                        help="대상 1개당 시각화용 대기 초 (기본 0.03; 실험 수치와 무관)")
    parser.add_argument("--snapshot", default=None,
                        help="종료 시 최종 화면을 텍스트 파일로 저장")
    parser.add_argument("--no-screen", action="store_true",
                        help="화면 지우기 없이 진행(로그가 길어질 수 있음)")
    args = parser.parse_args(argv)
    limit = max(1, min(700, int(args.limit)))
    state = LiveState(total=limit)
    state.experiment = (
        "E60 원자 프로그램 반증 대화 · 전체 700 표본"
        if limit == 700
        else f"E60 원자 프로그램 반증 대화 · 앞 {limit}/700 표본"
    )

    console = Console(highlight=False)
    live_kwargs = dict(console=console, refresh_per_second=8, screen=not args.no_screen)

    def on_update(s: LiveState):
        live.update(render_dashboard(s))

    try:
        with Live(render_dashboard(state), auto_refresh=True, **live_kwargs) as live:
            _run_e60(limit, max(0.0, args.pace), state, on_update, _keyboard_quit)
    except KeyboardInterrupt:
        state.stage = "키보드 중지"
        state.finished = time.monotonic()

    console.print(render_dashboard(state))
    if args.snapshot:
        write_snapshot(state, args.snapshot)
        console.print(f"[dim]snapshot → {args.snapshot}[/dim]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
