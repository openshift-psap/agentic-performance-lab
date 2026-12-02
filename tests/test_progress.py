import io
import logging

from scripts.experiment.progress import (
    EventHandler,
    LiveProgress,
    format_duration,
    plural,
    short_agent,
)


class Clock:
    """A monotonic clock the test can move by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _view(**kwargs) -> LiveProgress:
    kwargs.setdefault("name", "run-x")
    kwargs.setdefault("total", 1)
    kwargs.setdefault("stream", io.StringIO())
    kwargs.setdefault("tty", False)
    kwargs.setdefault("tick_seconds", 0)
    kwargs.setdefault("clock", Clock())
    return LiveProgress(**kwargs)


def _started(
    view, position=0, total=1, workload="personal_assistant", agent="1", attempt=1
):
    view.trace_started(
        position=position,
        total=total,
        session_id=f"s{position}",
        workload=workload,
        agent=agent,
        attempt=attempt,
    )


def _finished(
    view,
    position=0,
    workload="personal_assistant",
    agent="1",
    seconds=12.0,
    ok=True,
    attempt=1,
):
    view.trace_finished(
        position=position,
        session_id=f"s{position}",
        workload=workload,
        agent=agent,
        seconds=seconds,
        ok=ok,
        attempt=attempt,
    )


def test_durations_switch_to_hours_past_an_hour():
    assert format_duration(0) == "00:00"
    assert format_duration(65) == "01:05"
    assert format_duration(3725) == "01:02:05"
    assert format_duration(-5) == "00:00"


def test_plural_follows_the_count():
    assert plural(0, "trace") == "0 traces"
    assert plural(1, "trace") == "1 trace"
    assert plural(4, "agent") == "4 agents"


def test_agent_names_are_shortened_to_their_tail():
    assert short_agent("example-run-20261130-114332-50454f8e-openclaw-01") == "01"
    assert short_agent("agent-3") == "agent-3"
    assert short_agent("") == ""


def test_plain_stream_prints_one_line_per_event_and_no_escapes():
    stream = io.StringIO()
    clock = Clock()
    view = _view(stream=stream, clock=clock, subtitle="profile mix4")
    view.phase("deploy", "4 agents")
    _started(view, total=1)
    _finished(view, seconds=12.0)
    view.finish()
    text = stream.getvalue()
    assert "\x1b[" not in text
    assert "run-x · profile mix4" in text
    assert "deploy: 4 agents" in text
    assert "trace 1/1 started  personal_assistant  agent=1" in text
    assert "trace 1/1 done  00:12  personal_assistant" in text
    assert "run finished: 1 ok, 0 failed of 1 traces" in text


def test_status_block_shows_the_timeline_and_running_traces():
    clock = Clock()
    view = _view(total=3, clock=clock)
    view.phase("queue", "3 traces")
    clock.now = 10.0
    view.phase("dispatch", "3 traces")
    clock.now = 20.0
    _started(view, position=0, total=3, workload="personal_assistant", agent="1")
    clock.now = 80.0
    _finished(view, position=0, workload="personal_assistant", agent="1", seconds=60.0)
    clock.now = 90.0
    _started(view, position=1, total=3, workload="research_deep_search", agent="2")

    lines = view.status_lines()
    body = "\n".join(lines)

    assert lines[0].startswith("┌") and lines[0].endswith("┐")
    assert "✻ run-x" in body
    assert "✔ queue" in body
    assert "3 traces" in body
    assert "⠙ dispatch" in body or "dispatch" in body
    assert "1/3 done · 1 ok · 1 running · 1 queued" in body
    assert "#2 research_deep_search · agent 2" in body
    # The finished trace left the block; it scrolled up as a log record instead.
    assert "personal_assistant · agent 1" not in body


def test_failed_traces_stay_visible_and_are_counted():
    stream = io.StringIO()
    clock = Clock()
    view = _view(stream=stream, clock=clock)
    view.phase("dispatch")
    _started(view, workload="customer_support_ops")
    clock.now = 30.0
    _finished(view, workload="customer_support_ops", seconds=30.0, ok=False)
    body = "\n".join(view.status_lines())
    assert "1/1 done · 0 ok" not in body  # zero values are left out
    assert "1 failed" in body
    assert "✖ #1 customer_support_ops" in body
    view.finish({"failed": True})
    assert "0 ok, 1 failed of 1 traces" in stream.getvalue()


def test_retries_are_named_in_the_event_line():
    stream = io.StringIO()
    view = _view(stream=stream)
    _started(view, attempt=2)
    assert "attempt 2" in stream.getvalue()


def test_the_eta_appears_only_while_work_is_still_queued():
    clock = Clock()
    view = _view(total=4, clock=clock)
    clock.now = 10.0
    view.phase("dispatch")
    _started(view, position=0, total=4)
    _started(view, position=1, total=4)
    clock.now = 70.0
    _finished(view, position=0, seconds=60.0)

    # Two traces wait behind the running wave, so the estimate has a basis.
    assert "left" in "\n".join(view.status_lines())

    _started(view, position=2, total=4)
    _started(view, position=3, total=4)
    assert "left" not in "\n".join(view.status_lines())


def test_finished_runs_replace_the_footer_with_a_summary():
    clock = Clock()
    view = _view(total=2, clock=clock)
    view.phase("dispatch")
    _started(view, position=0, total=2, workload="personal_assistant")
    clock.now = 60.0
    _finished(view, position=0, workload="personal_assistant", seconds=60.0)
    _started(view, position=1, total=2, workload="research_deep_search")
    clock.now = 130.0
    _finished(view, position=1, workload="research_deep_search", seconds=70.0)
    clock.now = 140.0
    view.phase("complete", "results/run-x")
    view.finish()

    lines = view.status_lines()
    body = "\n".join(lines)
    assert "✔ 2 ok · 0 failed · 2 traces · 02:20" in body
    assert "personal_assistant" in body
    assert "avg 01:00" in body
    assert "avg 01:10" in body
    assert "results/run-x" in body
    assert "done ·" not in body


def test_colour_is_used_only_when_the_terminal_allows_it():
    plain = FakeTTY()
    _view(stream=plain, tty=True, color=False).phase("deploy")
    assert "\x1b[36m" not in plain.getvalue()
    assert "\x1b[1m" not in plain.getvalue()

    coloured = FakeTTY()
    _view(stream=coloured, tty=True, color=True).phase("deploy")
    assert "\x1b[36m" in coloured.getvalue()


def test_terminal_stream_is_redrawn_in_place_and_restores_the_cursor():
    stream = FakeTTY()
    view = _view(
        stream=stream,
        tty=True,
        total=2,
        subtitle="profile mix4",
        color=False,
    )
    view.phase("deploy", "2 agents")
    first = stream.getvalue()
    assert first.startswith("\x1b[?25l")
    assert "\x1b[2K" in first
    assert "run-x · profile mix4" in first
    assert "deploy" in first

    drawn = view._drawn
    assert drawn >= 2

    stream.seek(0)
    stream.truncate(0)
    view.phase("warm pool")
    redraw = stream.getvalue()
    assert redraw.startswith("\r\x1b[2K\x1b[1A")
    assert "\x1b[2K" in redraw
    assert "warm pool" in redraw

    view.finish()
    assert "\x1b[?25h" in stream.getvalue()


def test_the_block_is_a_bordered_panel_with_square_edges():
    view = _view(total=1, subtitle="profile mix4")
    view.phase("deploy", "1 agent")
    lines = view.status_lines()

    assert lines[0][0] == "┌" and lines[0][-1] == "┐"
    assert lines[-1][0] == "└" and lines[-1][-1] == "┘"
    assert {len(line) for line in lines} == {len(lines[0])}
    for line in lines[1:-1]:
        assert line.startswith("│ ")
        assert line.endswith(" │")


def test_the_sparkle_animates_while_the_run_is_live():
    clock = Clock()
    view = _view(clock=clock, subtitle="x")
    view.phase("deploy")
    first = view.status_lines()[1]
    clock.now = 0.4
    second = view.status_lines()[1]
    assert first != second
    assert "✻" in first and "✶" in second


def test_large_fleets_are_summarised_instead_of_listed():
    view = _view(total=20)
    for position in range(20):
        _started(
            view,
            position=position,
            total=20,
            workload="personal_assistant",
            agent=str(position),
        )
    body = "\n".join(view.status_lines())
    assert "… 12 more running" in body


def test_lines_never_exceed_the_block_width():
    view = _view(total=1, subtitle="profile " + "x" * 200)
    for line in view.status_lines():
        assert len(line) <= 100


def test_the_log_bridge_strips_the_controllers_own_timestamp():
    stream = io.StringIO()
    view = _view(stream=stream)
    handler = EventHandler(view)
    record = logging.LogRecord(
        name="trace-replay",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="[21:53:20] corpus: mapped 13 tool calls",
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    assert "corpus: mapped 13 tool calls" in stream.getvalue()
    assert "[21:53:20]" not in stream.getvalue()


def test_the_log_bridge_keeps_multiline_payloads_inside_the_block():
    stream = FakeTTY()
    view = _view(stream=stream, tty=True, color=False)
    view.phase("analyze")
    stream.seek(0)
    stream.truncate(0)
    EventHandler(view).emit(
        logging.LogRecord(
            name="trace-replay",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="line one\nline two",
            args=(),
            exc_info=None,
        )
    )
    text = stream.getvalue()
    assert "line one" in text
    assert "line two" in text
    assert text.count("\x1b[2K") >= 2


def test_a_run_that_fails_before_its_first_phase_never_draws_a_panel():
    stream = FakeTTY()
    view = _view(stream=stream, tty=True, total=2, color=False)
    view.finish({"failed": True})
    view.close()
    text = stream.getvalue()
    assert "┌" not in text
    assert "run-x" in text
    assert text.endswith("\x1b[?25h")
    assert "\n\n" not in text
