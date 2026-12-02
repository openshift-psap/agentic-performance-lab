"""Live observation of a running controller: phase timeline plus event log.

The controller reports phase changes, trace outcomes, and its own log lines to
a :class:`RunObserver`. The default observer does nothing, so other entry
points keep their plain logging. :class:`LiveProgress` renders those events for
a human: finished phases collapse into a timeline, the active phase carries a
spinner, running traces are listed underneath, and a footer carries the counts
and an estimate of the remaining time.

On a terminal the view owns the line range below the log and redraws it in
place. When the stream is not a terminal the same information degrades to one
grep-able line per event, which is what a redirected log file gets.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TextIO

BAR_WIDTH = 10
NAME_WIDTH = 9
MAX_TRACE_ROWS = 8
MAX_FAILED_ROWS = 5

SPINNER_UNICODE = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_ASCII = ("|", "/", "-", "\\")
SPARKLE_UNICODE = ("✻", "✽", "✶", "✳", "✢", "·")
SPARKLE_ASCII = ("*", "+", "*", "x", "+", ".")

RESET = "\x1b[0m"
STYLES = {
    "dim": "\x1b[2m",
    "bold": "\x1b[1m",
    "ok": "\x1b[32m",
    "fail": "\x1b[31m",
    "warn": "\x1b[33m",
    "accent": "\x1b[36m",
}


def format_duration(seconds: float) -> str:
    """Render an elapsed span as MM:SS, or HH:MM:SS past an hour."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def progress_bar(done: int, total: int, width: int = BAR_WIDTH) -> str:
    """Render completed work as a fixed-width ASCII bar, for plain logs."""
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = min(width, round(width * done / total))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def short_agent(agent: str) -> str:
    """Human-sized agent label: ``example-run-...-openclaw-01`` becomes ``01``."""
    label = str(agent or "")
    if len(label) <= 12:
        return label
    tail = label.rsplit("-", 1)[-1]
    return tail or label


def plural(count: int, word: str) -> str:
    """``1 trace`` and ``4 traces``."""
    return f"{count} {word}{'' if count == 1 else 's'}"


@dataclass(frozen=True)
class Cell:
    """A piece of a rendered line with one style."""

    text: str
    style: str = ""


Row = tuple[Cell, ...]


@dataclass(frozen=True)
class Theme:
    """Glyphs and colours for one terminal."""

    color: bool
    unicode: bool
    ok: str = "✔"
    fail: str = "✖"
    pending: str = "·"
    bullet: str = "✻"
    bar_filled: str = "▰"
    bar_empty: str = "▱"
    box_tl: str = "┌"
    box_tr: str = "┐"
    box_bl: str = "└"
    box_br: str = "┘"
    box_h: str = "─"
    box_v: str = "│"

    @classmethod
    def detect(cls, stream: TextIO, color: bool | None = None) -> "Theme":
        """Pick glyphs and colours the stream can actually render."""
        if color is None:
            color = stream.isatty() and not os.environ.get("NO_COLOR")
        return cls(color=color, unicode=_supports_unicode(stream))

    def glyph(self, name: str) -> str:
        """Return a glyph, falling back to ASCII on a limited terminal."""
        if self.unicode:
            return getattr(self, name)
        return {
            "ok": "+",
            "fail": "x",
            "pending": "-",
            "bullet": "*",
            "bar_filled": "#",
            "bar_empty": "-",
            "box_tl": "+",
            "box_tr": "+",
            "box_bl": "+",
            "box_br": "+",
            "box_h": "-",
            "box_v": "|",
        }[name]


def _supports_unicode(stream: TextIO) -> bool:
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        "⠋▰✔".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def render_row(row: Row, theme: Theme) -> str:
    """Plain text for a row, with ANSI styling when the terminal allows it."""
    if not theme.color:
        return "".join(cell.text for cell in row)
    return "".join(
        f"{STYLES[cell.style]}{cell.text}{RESET}" if cell.style else cell.text
        for cell in row
    )


@dataclass
class TraceState:
    """One trace as the view knows it: queued, running, or finished."""

    position: int
    workload: str
    agent: str
    started: float
    session_id: str = ""
    finished: float | None = None
    ok: bool | None = None
    attempt: int = 1
    seconds: float = 0.0

    @property
    def running(self) -> bool:
        return self.finished is None


@dataclass
class Phase:
    """One controller phase and the time it took."""

    name: str
    detail: str
    started: float
    finished: float | None = None


class RunObserver:
    """Base observer. Override what you need; doing nothing is valid."""

    def phase(self, name: str, detail: str = "") -> None:
        """A controller phase started."""

    def trace_started(
        self,
        *,
        position: int,
        total: int,
        session_id: str,
        workload: str,
        agent: str,
        attempt: int,
    ) -> None:
        """A trace attempt began executing."""

    def trace_finished(
        self,
        *,
        position: int,
        session_id: str,
        workload: str,
        agent: str,
        seconds: float,
        ok: bool,
        attempt: int,
    ) -> None:
        """A trace attempt ended, successfully or not."""

    def event(self, text: str) -> None:
        """A controller log line."""

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        """The run ended."""

    def close(self) -> None:
        """Release any background work. Safe to call twice."""


class LiveProgress(RunObserver):
    """Human-facing live view of a run."""

    def __init__(
        self,
        *,
        name: str,
        total: int,
        subtitle: str = "",
        stream: TextIO | None = None,
        tty: bool | None = None,
        tick_seconds: float = 0.1,
        clock=time.monotonic,
        color: bool | None = None,
    ) -> None:
        self._stream = stream or sys.stdout
        self._tty = self._stream.isatty() if tty is None else tty
        self._theme = Theme.detect(
            self._stream, color=color if tty is not False else False
        )
        self._name = name
        self._subtitle = subtitle
        self._total = total
        self._tick_seconds = tick_seconds
        self._clock = clock
        self._started = clock()
        self._phases: list[Phase] = []
        self._active: Phase | None = None
        self._states: dict[int, TraceState] = {}
        self._drawn = 0
        self._finished = False
        self._summary: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None
        if self._tty:
            self._stream.write("\x1b[?25l")
            self._stream.flush()
        self._plain(f"{name}{' · ' + subtitle if subtitle else ''}")
        self._start_ticker()

    # -- observer API -----------------------------------------------------

    def phase(self, name: str, detail: str = "") -> None:
        with self._lock:
            now = self._clock()
            if self._active is not None:
                self._active.finished = now
                self._phases.append(self._active)
            self._active = Phase(name=name, detail=detail, started=now)
            if not self._tty:
                self._plain(f"{name}{': ' + detail if detail else ''}")
            self._redraw()

    def trace_started(
        self,
        *,
        position: int,
        total: int,
        session_id: str,
        workload: str,
        agent: str,
        attempt: int,
    ) -> None:
        with self._lock:
            self._total = max(self._total, total)
            self._states[position] = TraceState(
                position=position,
                workload=workload,
                agent=agent,
                started=self._clock(),
                session_id=session_id,
                attempt=attempt,
            )
            if not self._tty:
                suffix = f" attempt {attempt}" if attempt > 1 else ""
                self._plain(
                    f"trace {position + 1}/{total} started  {workload}  "
                    f"agent={agent}{suffix}"
                )
            self._redraw()

    def trace_finished(
        self,
        *,
        position: int,
        session_id: str,
        workload: str,
        agent: str,
        seconds: float,
        ok: bool,
        attempt: int,
    ) -> None:
        with self._lock:
            state = self._states.get(position)
            if state is None:
                state = TraceState(
                    position=position,
                    workload=workload,
                    agent=agent,
                    started=self._clock(),
                    session_id=session_id,
                )
                self._states[position] = state
            state.finished = self._clock()
            state.ok = ok
            state.attempt = attempt
            state.seconds = seconds
            state.session_id = session_id or state.session_id
            label = "done" if ok else "FAILED"
            if self._tty:
                self._event(
                    f"{self._paint(self._mark(ok), 'ok' if ok else 'fail')} "
                    f"#{position + 1} {workload}  {format_duration(seconds)}"
                    + (f"  retry {attempt}" if attempt > 1 else "")
                )
            else:
                suffix = f" attempt {attempt}" if attempt > 1 else ""
                self._plain(
                    f"trace {position + 1}/{self._total} {label}  "
                    f"{format_duration(seconds)}  {workload}{suffix}"
                )
            self._redraw()

    def event(self, text: str) -> None:
        """Show a controller log line without disturbing the status block."""
        with self._lock:
            for line in str(text).splitlines() or [""]:
                self._event(line)
            self._redraw()

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._summary = summary or {}
            now = self._clock()
            if self._active is not None:
                self._active.finished = now
                self._phases.append(self._active)
                self._active = None
            self._stop.set()
            if self._tty:
                self._clear_block()
                # A failure raised before the first phase (an invalid trace
                # plan, a missing corpus) leaves nothing to summarise; keep the
                # log line that already names the run and let the error print.
                if self._phases:
                    self._draw_block()
                self._stream.write("\x1b[?25h")
                self._stream.flush()
            else:
                failed = self._summary.get("failed") is True
                counts = self._counts()
                elapsed = format_duration(now - self._started)
                line = (
                    f"run finished: {counts['ok']} ok, {counts['failed']} failed "
                    f"of {self._total} traces in {elapsed}"
                )
                if failed and self._summary.get("errors_path"):
                    line += f" (see {self._summary['errors_path']})"
                self._plain(line)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            if not self._tty:
                return
            # The block's last line has no newline, so finish the line before
            # the shell prompt returns.
            if self._drawn:
                self._stream.write("\n")
            self._stream.write("\x1b[?25h")
            self._stream.flush()

    # -- model ------------------------------------------------------------

    def _mark(self, ok: bool | None) -> str:
        if ok is True:
            return self._theme.glyph("ok")
        if ok is False:
            return self._theme.glyph("fail")
        return self._theme.glyph("pending")

    def _counts(self) -> dict[str, int]:
        ok = sum(1 for state in self._states.values() if state.ok is True)
        failed = sum(1 for state in self._states.values() if state.ok is False)
        running = sum(1 for state in self._states.values() if state.running)
        settled = ok + failed
        return {
            "ok": ok,
            "failed": failed,
            "running": running,
            "queued": max(0, self._total - settled - running),
            "settled": settled,
        }

    def _spinner(self) -> str:
        frames = SPINNER_UNICODE if self._theme.unicode else SPINNER_ASCII
        return frames[int(self._clock() * 10) % len(frames)]

    def _sparkle(self) -> str:
        frames = SPARKLE_UNICODE if self._theme.unicode else SPARKLE_ASCII
        return frames[int(self._clock() * 6) % len(frames)]

    def _eta(self, now: float) -> float | None:
        """Remaining time for the waves that have not started yet.

        Traces run in parallel, so a run with everything already dispatched has
        no honest estimate: report one only while work is still queued.
        """
        counts = self._counts()
        if counts["queued"] <= 0:
            return None
        finished = [s.seconds for s in self._states.values() if s.ok is not None]
        if not finished:
            return None
        average = sum(finished) / len(finished)
        parallel = max(1, counts["running"] or counts["queued"])
        waves = -(-counts["queued"] // parallel)
        return average * waves

    def _bar(self, done: int, total: int) -> str:
        if total <= 0:
            return self._theme.glyph("bar_empty") * BAR_WIDTH
        filled = min(BAR_WIDTH, round(BAR_WIDTH * done / total))
        return self._theme.glyph("bar_filled") * filled + self._theme.glyph(
            "bar_empty"
        ) * (BAR_WIDTH - filled)

    # -- rendering --------------------------------------------------------

    def status_lines(self) -> list[str]:
        """The status block as plain text, without terminal escapes."""
        return ["".join(cell.text for cell in row) for row in self._rows()]

    def _rows(self) -> list[Row]:
        width = self._width()
        inner = width - 4
        now = self._clock()
        content: list[Row] = [self._header_row(inner), self._blank_row(inner)]
        for phase in self._phases:
            content.append(self._phase_row(phase, now, inner))
        if self._active is not None:
            content.append(self._phase_row(self._active, now, inner))
        traces = self._trace_rows(now, inner)
        if traces:
            content.extend(traces)
        content.append(self._blank_row(inner))
        if self._finished:
            content.extend(self._summary_rows(inner))
        else:
            content.append(self._footer_row(now, inner))
        return self._box(content, width)

    def _blank_row(self, width: int) -> Row:
        return (Cell(" " * width),)

    def _box(self, content: list[Row], width: int) -> list[Row]:
        """Wrap the block in a border, padded so every line has one width."""
        inner = width - 4
        glyph = self._theme.glyph
        edge = glyph("box_v")
        rows: list[Row] = [
            (
                Cell(
                    glyph("box_tl") + glyph("box_h") * (width - 2) + glyph("box_tr"),
                    "dim",
                ),
            )
        ]
        for row in content:
            text = "".join(cell.text for cell in row)
            if len(text) > inner:
                row = (Cell(text[: inner - 1] + "…", row[-1].style if row else ""),)
                text = row[0].text
            rows.append(
                (
                    Cell(edge + " ", "dim"),
                    *row,
                    Cell(" " * (inner - len(text))),
                    Cell(" " + edge, "dim"),
                )
            )
        rows.append(
            (
                Cell(
                    glyph("box_bl") + glyph("box_h") * (width - 2) + glyph("box_br"),
                    "dim",
                ),
            )
        )
        return rows

    def _header_row(self, width: int) -> Row:
        sparkle = self._theme.glyph("bullet") if self._finished else self._sparkle()
        cells: list[Cell] = [
            Cell(sparkle + " ", "accent"),
            Cell(self._name, "bold"),
        ]
        if self._subtitle:
            cells.append(Cell(f" · {self._subtitle}", "dim"))
        return self._fit_row(cells, width)

    def _phase_row(self, phase: Phase, now: float, width: int) -> Row:
        done = phase.finished is not None
        # A finished phase is a record; the running one pulses like the
        # assistant sparkle, while each agent keeps its own spinner below.
        glyph = self._theme.glyph("ok") if done else self._sparkle()
        style = "ok" if done else "accent"
        duration = format_duration((phase.finished or now) - phase.started)
        prefix = 2 + NAME_WIDTH + 2
        detail_width = max(0, width - prefix - len(duration) - 1)
        detail = (
            phase.detail
            if len(phase.detail) <= detail_width
            else (phase.detail[: max(0, detail_width - 1)] + "…")
        )
        cells: list[Cell] = [
            Cell(glyph + " ", style),
            Cell(phase.name.ljust(NAME_WIDTH) + "  "),
        ]
        if detail:
            cells.append(Cell(detail, "dim"))
        return self._row(cells, duration, width)

    def _trace_rows(self, now: float, width: int) -> list[Row]:
        running = sorted(
            (state for state in self._states.values() if state.running),
            key=lambda state: state.position,
        )
        failed = sorted(
            (state for state in self._states.values() if state.ok is False),
            key=lambda state: state.position,
        )
        rows: list[Row] = []
        for state in running[:MAX_TRACE_ROWS]:
            rows.append(
                self._trace_row(
                    state,
                    now,
                    width,
                    glyph=(
                        self._theme.glyph("pending")
                        if self._finished
                        else self._spinner()
                    ),
                    style="dim" if self._finished else "accent",
                )
            )
        if len(running) > MAX_TRACE_ROWS:
            rows.append(
                self._hint_row(f"… {len(running) - MAX_TRACE_ROWS} more running", width)
            )
        for state in failed[:MAX_FAILED_ROWS]:
            rows.append(
                self._trace_row(
                    state, now, width, glyph=self._theme.glyph("fail"), style="fail"
                )
            )
        if len(failed) > MAX_FAILED_ROWS:
            rows.append(
                self._hint_row(f"… {len(failed) - MAX_FAILED_ROWS} more failed", width)
            )
        return rows

    def _trace_row(
        self, state: TraceState, now: float, width: int, *, glyph: str, style: str
    ) -> Row:
        elapsed = state.seconds if state.finished is not None else now - state.started
        agent = short_agent(state.agent)
        suffix = f" · agent {agent}" if agent else ""
        duration = format_duration(elapsed)
        marker = f"#{state.position + 1} "
        prefix = 4 + 2 + len(marker)
        label_width = max(0, width - prefix - len(suffix) - len(duration) - 1)
        workload = state.workload
        if len(workload) > label_width:
            workload = workload[: max(0, label_width - 1)] + "…"
        cells: list[Cell] = [
            Cell("    "),
            Cell(glyph + " ", style),
            Cell(marker),
            Cell(workload),
        ]
        if suffix:
            cells.append(Cell(suffix, "dim"))
        return self._row(cells, duration, width)

    def _hint_row(self, text: str, width: int) -> Row:
        return self._fit_row([Cell("    "), Cell(text, "dim")], width)

    def _footer_row(self, now: float, width: int) -> Row:
        counts = self._counts()
        bar = self._bar(counts["settled"], self._total)
        parts = [f"{counts['settled']}/{self._total} done"]
        if counts["ok"]:
            parts.append(f"{counts['ok']} ok")
        if counts["failed"]:
            parts.append(f"{counts['failed']} failed")
        if counts["running"]:
            parts.append(f"{counts['running']} running")
        if counts["queued"]:
            parts.append(f"{counts['queued']} queued")
        parts.append(format_duration(now - self._started))
        eta = self._eta(now)
        if eta is not None:
            parts.append(f"~{format_duration(eta)} left")
        cells: list[Cell] = [
            Cell(bar, "ok" if counts["settled"] else "dim"),
            Cell("  " + " · ".join(parts), "dim"),
        ]
        return self._fit_row(cells, width)

    def _summary_rows(self, width: int) -> list[Row]:
        counts = self._counts()
        elapsed = format_duration(self._clock() - self._started)
        failed = counts["failed"] > 0
        glyph = self._theme.glyph("fail") if failed else self._theme.glyph("ok")
        headline = (
            f"{counts['ok']} ok · {counts['failed']} failed · "
            f"{plural(self._total, 'trace')} · {elapsed}"
        )
        rows: list[Row] = [
            self._fit_row(
                [
                    Cell(glyph + " ", "fail" if failed else "ok"),
                    Cell(headline, "dim"),
                ],
                width,
            )
        ]
        for workload, state_list in self._by_workload():
            seconds = [state.seconds for state in state_list if state.seconds > 0]
            if not seconds:
                continue
            average = format_duration(sum(seconds) / len(seconds))
            rows.append(
                self._fit_row(
                    [
                        Cell("    "),
                        Cell(workload.ljust(24)),
                        Cell(f"{plural(len(state_list), 'trace')}  ", "dim"),
                        Cell(f"avg {average}", "dim"),
                    ],
                    width,
                )
            )
        errors_path = (self._summary or {}).get("errors_path")
        if failed and errors_path:
            rows.append(
                self._fit_row(
                    [Cell("    "), Cell(f"errors {errors_path}", "dim")], width
                )
            )
        return rows

    def _by_workload(self) -> list[tuple[str, list[TraceState]]]:
        groups: dict[str, list[TraceState]] = {}
        for state in sorted(self._states.values(), key=lambda item: item.position):
            groups.setdefault(state.workload, []).append(state)
        return list(groups.items())

    def _row(self, cells: list[Cell], right: str, width: int) -> Row:
        left = "".join(cell.text for cell in cells)
        pad = max(1, width - len(left) - len(right))
        return (*cells, Cell(" " * pad), Cell(right, "dim"))

    def _fit_row(self, cells: list[Cell], width: int) -> Row:
        text = "".join(cell.text for cell in cells)
        if len(text) <= width:
            return tuple(cells)
        return (Cell(text[: width - 1] + "…", cells[-1].style if cells else ""),)

    def _paint(self, text: str, style: str) -> str:
        if not self._theme.color:
            return text
        return f"{STYLES[style]}{text}{RESET}"

    # -- terminal ---------------------------------------------------------

    def _width(self) -> int:
        # Ask the kernel for the pty size: COLUMNS in the environment is often
        # stale after a resize, and a single over-wide line wraps and breaks
        # the row arithmetic that keeps the block in place.
        columns = 0
        try:
            columns = os.get_terminal_size(self._stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            try:
                columns = shutil.get_terminal_size((120, 20)).columns
            except OSError:
                columns = 120
        return min(100, max(40, columns - 2))

    def _fit(self, text: str) -> str:
        width = self._width()
        return text if len(text) <= width else text[: width - 1] + "…"

    def _clear_block(self) -> None:
        if not self._drawn:
            return
        # The last block line carries no newline, so the cursor sits at its end
        # and never on a row below the block.  That keeps the relative cursor
        # moves correct when writing the block made the terminal scroll.
        parts = ["\r\x1b[2K"]
        for _ in range(self._drawn - 1):
            parts.append("\x1b[1A\r\x1b[2K")
        self._stream.write("".join(parts))
        self._drawn = 0

    def _draw_block(self) -> None:
        rows = self._rows()
        # One write per frame: a slow terminal repainting line by line is what
        # makes a live block look like it is flickering.
        self._stream.write(
            "\n".join("\x1b[2K" + render_row(row, self._theme) for row in rows)
        )
        # Nothing belongs below the block, so clear any remnant of a longer
        # previous frame or of a line that wrapped after a resize.
        self._stream.write("\x1b[0J")
        self._drawn = len(rows)
        self._stream.flush()

    def _redraw(self) -> None:
        if not self._tty or self._finished:
            return
        if not self._phases and self._active is None:
            # Until the run reaches its first phase there is no timeline to
            # show, only the log line printed at start-up.
            return
        self._clear_block()
        self._draw_block()

    def _plain(self, text: str) -> None:
        """One log line, whether or not the stream is a terminal."""
        stamp = datetime.now().strftime("%H:%M:%S")
        self._stream.write(f"{stamp}  {self._fit(text)}\n")
        self._stream.flush()

    def _event(self, text: str) -> None:
        if self._tty:
            self._clear_block()
            self._stream.write(self._fit(text) + "\n")
            self._stream.flush()
        else:
            self._plain(text)

    def _start_ticker(self) -> None:
        if not self._tty or self._tick_seconds <= 0:
            return

        def loop() -> None:
            while not self._stop.wait(self._tick_seconds):
                with self._lock:
                    self._redraw()

        self._ticker = threading.Thread(target=loop, name="run-progress", daemon=True)
        self._ticker.start()


_STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2}\]\s*")


class EventHandler(logging.Handler):
    """Send controller log records to the live view instead of raw stdout.

    Without this the controller's own log lines land between the view's cursor
    movements and tear the status block apart.
    """

    def __init__(self, view: LiveProgress, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._view = view

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - logging never raises here
            return
        for line in _STAMP.sub("", message).splitlines() or [""]:
            self._view.event(line)
