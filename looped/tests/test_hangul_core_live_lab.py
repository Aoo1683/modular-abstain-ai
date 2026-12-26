import io
from contextlib import redirect_stdout

from rich.console import Console

from hangul_core.live_lab import LiveState, main, render_dashboard, write_snapshot


def test_live_dashboard_renders_progress_metrics_and_recent_rows():
    state = LiveState(total=10, done=4, solved=2, abstained=1, promoted=1, probes=5, applied=1)
    state.note(("#003", "solved", "2", "induced_rule_0"))
    buf = io.StringIO()
    Console(file=buf, width=118, color_system=None).print(render_dashboard(state))
    text = buf.getvalue()
    assert "HANGUL-CORE" in text and "4/10" in text and "40.0%" in text
    assert "solved 2" in text and "abstain 1" in text and "applied 1" in text
    assert "induced_rule_0" in text


def test_live_lab_cli_small_run_writes_snapshot(tmp_path):
    snap = tmp_path / "live_snapshot.txt"
    out = io.StringIO()
    with redirect_stdout(out):
        rc = main(["--limit", "2", "--pace", "0", "--no-screen", "--snapshot", str(snap)])
    assert rc == 0
    text = snap.read_text(encoding="utf-8")
    assert "2/2" in text and "완료" in text and "applied" in text
