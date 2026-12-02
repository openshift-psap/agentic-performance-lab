import io

import pytest

from trace_replay_sim import mock_llm


def test_exported_mock_spans_use_the_wall_clock_anchor(monkeypatch):
    emitted = []
    monkeypatch.setattr(mock_llm, "_export_span", lambda *args: emitted.append(args))

    class Recorder:
        def emit(self, record):
            self.record = record

    recorder = Recorder()
    handler = mock_llm.make_handler(None, recorder, mode="turns", timing="humaneval-vllm-c1")
    receiver_ns = 10_000_000_000
    receiver_wall_ns = 1_700_000_000_000_000_000
    handler._record_and_span(
        None, {"session_id": "test", "turn_seq": 0},
        "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01", {"messages": []},
        mode="stream", t_recv_ns=receiver_ns, t_recv_wall_ns=receiver_wall_ns,
        t_body_read_ns=receiver_ns + 10_000_000,
        t_body_read_wall_ns=receiver_wall_ns + 10_000_000,
        t_first_emit_ns=receiver_ns + 20_000_000,
        t_end_emit_ns=receiver_ns + 60_000_000,
        ttft_s=0.01, itl_s=0.01, decode_s=0.04, profile="simulated",
        output_tokens=5, input_tokens=10, recorded_ms=0, finish_reason="stop", n_tool_calls=0,
    )
    spans = {event[2]: event for event in emitted}
    assert spans["mock-llm.turn"][3:5] == (receiver_wall_ns, receiver_wall_ns + 60_000_000)
    assert spans["mock-llm.first_content"][3:5] == (receiver_wall_ns + 20_000_000, receiver_wall_ns + 21_000_000)
    assert recorder.record["decode_measured_ms"] == 40.0


def test_simulator_uses_configured_pacing_without_a_network_server(monkeypatch):
    monkeypatch.setenv("SIMULATED_TIMING_OVERRIDE", "1")
    monkeypatch.setenv("SIMULATED_TTFT_MS", "85")
    monkeypatch.setenv("SIMULATED_ITL_MS", "5")
    monkeypatch.setattr(mock_llm, "response_processing_tail_ms", lambda *args: 0)
    sleeps = []
    monkeypatch.setattr(mock_llm.time, "sleep", sleeps.append)

    class Recorder:
        def emit(self, record):
            self.record = record

    recorder = Recorder()
    handler = mock_llm.make_handler(None, recorder, mode="turns", timing="humaneval-vllm-c1")
    instance = handler.__new__(handler)
    instance.wfile = io.BytesIO()
    instance.send_response = lambda *args: None
    instance.send_header = lambda *args: None
    instance.end_headers = lambda: None
    now = mock_llm.time.perf_counter_ns()
    wall = mock_llm.time.time_ns()
    instance._sse({"session_id": "test", "turn_seq": 0, "content": "hello",
                   "output_tokens": 4, "input_tokens": 10, "reasoning_tokens": 0},
                  "replay", "", now, wall, {"messages": []}, now, wall)
    assert recorder.record["profile"] == "simulated"
    assert recorder.record["ttft_set_ms"] == 85
    assert recorder.record["itl_set_ms"] == 5
    assert recorder.record["decode_set_ms"] == 15
    assert sum(sleeps) == pytest.approx(0.1)
