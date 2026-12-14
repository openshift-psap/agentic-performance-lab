import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

from trace_replay_sim import mock_llm
from trace_replay_sim.ingest import ingest
from trace_replay_sim.mock_llm import (
    ReplayIndex,
    compute_timing,
    is_phantom_turn,
    parse_traceparent,
    resolve_profile,
    serve,
)
from trace_replay_sim.driver import drive, drive_client_turns


FIXTURE = Path(__file__).parent / "fixtures" / "sample_exgentic_row.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int) -> None:
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.2)
            return
        except Exception:
            time.sleep(0.05)
    raise AssertionError("mock llm did not start")


def test_mock_llm_and_driver_roundtrip(tmp_path: Path):
    corpus = tmp_path / "replay.json"
    ingest(out_path=corpus, local_path=FIXTURE, limit=1)

    port = _free_port()
    thread = threading.Thread(
        target=serve,
        kwargs={"host": "127.0.0.1", "port": port, "corpus_path": str(corpus), "mode": "text", "timing": "instant"},
        daemon=True,
    )
    thread.start()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.2)
            break
        except Exception:
            pass
    else:
        raise AssertionError("mock llm did not start")

    raw = json.dumps({
        "model": "replay",
        "messages": [{"role": "user", "content": "<!--replay-session:fixture-swe-001-->\nFix the failing unit test in src/app.py"}],
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        body = json.loads(resp.read())
    assert "Patched src/app.py" in body["choices"][0]["message"]["content"]

    out = tmp_path / "run"
    summary = drive(
        corpus=corpus,
        out_dir=out,
        layer="mock-direct",
        url=f"http://127.0.0.1:{port}",
        model="replay",
        token="",
        concurrency=1,
        limit=1,
        timeout=10,
        stream=False,
    )
    assert summary["ok"] == 1
    assert summary["errors"] == 0
    assert summary["e2e_p50_ms"] is not None


def test_drive_client_turns_resumes_at_each_recorded_boundary(tmp_path: Path):
    corpus = tmp_path / "replay.json"
    corpus.write_text(json.dumps({
        "sessions": [{
            "session_id": "client-flow",
            "user_prompt": "start",
            "turns": [
                {"index": 0, "content": "turn zero", "tool_calls": []},
                {"index": 1, "content": "turn one", "tool_calls": []},
                {"index": 2, "content": "turn two", "tool_calls": []},
            ],
            "client_events": [
                {"turn_index": 0, "content": "start"},
                {"turn_index": 2, "content": "come back"},
            ],
        }],
    }), encoding="utf-8")
    port = _free_port()
    edges = tmp_path / "edges.jsonl"
    thread = threading.Thread(
        target=serve,
        kwargs={
            "host": "127.0.0.1",
            "port": port,
            "corpus_path": str(corpus),
            "mode": "text",
            "timing": "instant",
            "edges_path": str(edges),
        },
        daemon=True,
    )
    thread.start()
    _wait_ready(port)

    summary = drive_client_turns(
        corpus=corpus,
        out_dir=tmp_path / "run",
        layer="mock-direct",
        url=f"http://127.0.0.1:{port}",
        model="replay",
        token="",
        timeout=10,
        stream=False,
    )

    assert summary["mode"] == "client-turns"
    assert summary["client_events"] == 2
    assert summary["ok"] == 2
    served = [json.loads(line)["turn_seq"] for line in edges.read_text(encoding="utf-8").splitlines()]
    assert served == [0, 2]


# --------------------------------------------------------------------------- #
# Pure timing / correlation unit tests (no server).                           #
# --------------------------------------------------------------------------- #

def test_compute_timing_uses_profile_not_duration():
    # decode = (output_tokens - 1) * ITL, from the profile only.
    ttft_s, itl_s, decode_s, name = compute_timing(5, "humaneval-vllm-c1")
    assert name == "humaneval-vllm-c1"
    assert round(ttft_s * 1000, 1) == 51.0
    assert round(itl_s * 1000, 1) == 16.8
    assert round(decode_s * 1000, 1) == round(4 * 16.8, 1)
    # single-token turn has zero decode; first token accounted by TTFT.
    _, _, decode_one, _ = compute_timing(1, "humaneval-vllm-c1")
    assert decode_one == 0.0


def test_replay_run_key_survives_client_boundaries_without_sharing_other_runs():
    session = {"session_id": "s", "user_prompt": "start", "turns": [
        {"index": 0, "content": "one", "input_tokens": 10, "output_tokens": 1, "tool_calls": []},
        {"index": 1, "content": "two", "input_tokens": 20, "output_tokens": 1, "tool_calls": []},
    ]}
    index = ReplayIndex({"sessions": [session], "by_id": {"s": session}})
    key = "a" * 32
    def request(turn):
        return {"messages": [{"role": "user", "content":
            f"REPLAY_SESSION_ID=s\nREPLAY_RUN_KEY={key}\n<!--replay-client-turn:{turn}-->start"}]}
    first = index.resolve(request(0), "turns", trace_id="1" * 32)
    second = index.resolve(request(1), "turns", trace_id="2" * 32)
    assert first["prefill_key"] == second["prefill_key"] == key
    assert [first["turn_seq"], second["turn_seq"]] == [0, 1]
    other = index.resolve({"messages": [{"role": "user", "content":
        "REPLAY_SESSION_ID=s\nREPLAY_RUN_KEY=" + "b" * 32 + "\n<!--replay-client-turn:0-->start"}]},
        "turns", trace_id="3" * 32)
    assert other["turn_seq"] == 0
    assert other["prefill_key"] != first["prefill_key"]


def test_prefill_cold_turn0_warm_after(monkeypatch):
    """Prefix-cache aware prefill: cold turn-0 prefills the whole context, warm
    turns only the per-turn delta -- reproducing the baseline 51ms->804ms jump on
    turn 0 and collapsing back toward the profile TTFT afterwards.
    """
    monkeypatch.delenv("MOCK_PREFILL_SCALING", raising=False)  # default ON
    mock_llm._SESSION_PREFIX_TOKENS.clear()

    # No context info -> base profile TTFT unchanged.
    ttft_base, _, _, _ = compute_timing(5, "humaneval-vllm-c1")
    assert round(ttft_base * 1000, 1) == 51.0

    # Turn 0 of a fresh session: whole ~7862-token context prefilled cold.
    new0 = mock_llm.prefill_new_tokens("sess-A", 7862)
    assert new0 == 7862 - mock_llm.PREFILL_REF_TOKENS
    ttft0, _, _, _ = compute_timing(5, "humaneval-vllm-c1", new0)
    assert abs(ttft0 * 1000 - 804.5) < 6.0  # baseline cold TTFT

    # Turn 1: context grew by ~120 tokens -> only the delta is prefilled (warm).
    new1 = mock_llm.prefill_new_tokens("sess-A", 7982)
    assert new1 == 120
    ttft1, _, _, _ = compute_timing(5, "humaneval-vllm-c1", new1)
    assert round(ttft1 * 1000, 1) == round(51.0 + 120 * mock_llm.PREFILL_PER_TOKEN_MS, 1)
    assert ttft1 < ttft0  # warm << cold

    # A different session starts cold again (independent prefix cache).
    assert mock_llm.prefill_new_tokens("sess-B", 7862) == 7862 - mock_llm.PREFILL_REF_TOKENS

    # Opt-out restores the flat profile TTFT regardless of new tokens.
    monkeypatch.setenv("MOCK_PREFILL_SCALING", "0")
    ttft_off, _, _, _ = compute_timing(5, "humaneval-vllm-c1", 7745)
    assert round(ttft_off * 1000, 1) == 51.0


def test_resolve_reasoning_tokens_carves_from_output(monkeypatch):
    """Reasoning tokens come from the turn field / env, clamped to output-1."""
    monkeypatch.setattr(mock_llm, "REASONING_TOKENS_ENV", None)
    monkeypatch.setattr(mock_llm, "REASONING_FRACTION", 0.0)
    assert mock_llm.resolve_reasoning_tokens(100) == 0            # default OFF
    assert mock_llm.resolve_reasoning_tokens(100, 40) == 40       # per-turn field
    assert mock_llm.resolve_reasoning_tokens(10, 999) == 9        # clamp to output-1
    assert mock_llm.resolve_reasoning_tokens(1, 5) == 0           # keep >=1 visible
    monkeypatch.setattr(mock_llm, "REASONING_FRACTION", 0.2)
    assert mock_llm.resolve_reasoning_tokens(100) == 20           # fraction path
    monkeypatch.setattr(mock_llm, "REASONING_TOKENS_ENV", "30")
    assert mock_llm.resolve_reasoning_tokens(100) == 30           # fixed-count env wins


def _stream_deltas(port: int, prompt: str, trace_id: str = "d" * 32) -> list[dict]:
    raw = json.dumps({"model": "replay", "stream": True,
                      "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=raw,
        headers={"Content-Type": "application/json",
                 "traceparent": f"00-{trace_id}-{'0'*16}-01"}, method="POST")
    deltas = []
    with urllib.request.urlopen(req, timeout=10) as resp:
        for line in resp.read().decode().splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                ch = obj.get("choices") or []
                if ch and ch[0].get("delta"):
                    deltas.append(ch[0]["delta"])
    return deltas


def test_reasoning_preamble_precedes_visible_content(tmp_path: Path, monkeypatch):
    """A reasoning turn streams <think>..</think> BEFORE any visible content,
    carved from output_tokens (total decode budget unchanged)."""
    monkeypatch.setattr(mock_llm, "OTLP_ENDPOINT", "")
    monkeypatch.setattr(mock_llm, "REASONING_MODE", "think_tags")
    monkeypatch.setattr(mock_llm, "REASONING_TOKENS_ENV", None)
    monkeypatch.setattr(mock_llm, "REASONING_FRACTION", 0.0)
    sid = "reason-001"
    corpus = tmp_path / "reason.json"
    corpus.write_text(json.dumps({"sessions": [{
        "session_id": sid, "turns": [
            {"index": 0, "output_tokens": 20, "input_tokens": 10,
             "content": "final answer here", "reasoning_tokens": 8, "tool_calls": []},
        ]}]}), encoding="utf-8")
    port = _free_port()
    threading.Thread(target=serve, kwargs={
        "host": "127.0.0.1", "port": port, "corpus_path": str(corpus),
        "mode": "turns", "timing": "instant"}, daemon=True).start()
    _wait_ready(port)

    deltas = _stream_deltas(port, f"<!--replay-session:{sid}-->\ngo")
    joined = "".join(d.get("content", "") for d in deltas)
    assert "<think>" in joined and "</think>" in joined
    # think block closes before the visible content begins
    assert joined.index("</think>") < joined.index("final") if "final" in joined else True
    assert len(deltas) == 20  # reasoning carved from output_tokens, not added



    name, ttft, itl = resolve_profile("does-not-exist")
    assert name == "rhaiis"  # unknown -> default, never duration-fitting
    assert (ttft, itl) == (130.0, 7.0)


def test_phantom_turn_detection():
    assert is_phantom_turn({"output_tokens": 0, "input_tokens": 0, "content": "", "tool_calls": []})
    assert not is_phantom_turn({"output_tokens": 5, "content": "hi", "tool_calls": []})
    assert not is_phantom_turn({"output_tokens": 0, "content": "", "tool_calls": [{"id": "x"}]})


def test_swe_bash_command_reaches_openclaw_before_execution_mapping(monkeypatch):
    monkeypatch.setenv("MAP_TOOLS_TO_SANDBOX", "1")
    original = "python -m pytest astropy/io/ascii/tests/test_html.py"
    calls = mock_llm.openai_tool_calls([{
        "name": "mcp__environment__bash",
        "arguments": {"command": original},
        "swe_original_command": original,
        "mapped_command": ["python3", "/tmp/trace-replay-tool-calls/0001-000.py"],
    }])
    assert calls[0]["function"]["name"] == "exec"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": original}


def test_hermes_tool_calls_use_the_replay_mcp_bridge():
    replay = {
        "session_id": "hermes-session",
        "turn_seq": 2,
        "replay_run_key": "b" * 32,
        "content": "should be suppressed on a tool turn",
        "tool_calls": [{"name": "mcp__environment__lookup", "arguments": {"id": 7}}],
    }

    calls = mock_llm.openai_tool_calls(
        replay["tool_calls"],
        trace_id="a" * 32,
        run_key="b" * 32,
        hermes_replay=True,
        session_id=replay["session_id"],
        turn_seq=replay["turn_seq"],
    )
    response = mock_llm.chat_completion(
        replay,
        "replay",
        hermes_replay=True,
        trace_id="a" * 32,
    )

    assert calls[0]["function"]["name"] == "mcp__trace_replay__execute_recorded_tool"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "session_id": "hermes-session",
        "turn": 2,
        "call": 0,
        "recorded_tool_name": "mcp__environment__lookup",
        "trace_id": "a" * 32,
        "run_key": "b" * 32,
    }
    message = response["choices"][0]["message"]
    assert message["content"] == ""
    assert message["tool_calls"] == calls


def test_tool_result_distinguishes_missing_call_from_empty_result():
    session = {
        "session_id": "tool-result-session",
        "turns": [{"tool_calls": [{"recorded_result": ""}, {"recorded_result": "saved"}]}],
    }
    index = ReplayIndex(
        {"sessions": [session], "by_id": {"tool-result-session": session}}
    )

    assert index.tool_result("tool-result-session", 0, 0) == ""
    assert index.tool_result("tool-result-session", 0, 1) == "saved"
    assert index.tool_result("tool-result-session", 0, 2) is None
    assert index.tool_result("unknown-session", 0, 0) is None


def test_tool_call_returns_only_saved_backend_inputs():
    session = {
        "session_id": "tool-call-session",
        "workload": "customer_support_ops",
        "workload_profile": "tau2",
        "turns": [{
            "tool_calls": [{
                "name": "lookup",
                "arguments": {"reservation_id": "R1"},
                "recorded_result": "saved output",
            }],
        }],
    }
    index = ReplayIndex(
        {"sessions": [session], "by_id": {"tool-call-session": session}}
    )

    assert index.tool_call("tool-call-session", 0, 0) == {
        "session_id": "tool-call-session",
        "workload": "customer_support_ops",
        "benchmark": "tau2",
        "replay_turn": 0,
        "turn": 0,
        "call": 0,
        "tool": "lookup",
        "arguments": {"reservation_id": "R1"},
        "recorded_result_bytes": len("saved output"),
    }
    assert index.tool_call("tool-call-session", 0, 1) is None


def test_mapped_tool_stream_uses_full_decode_budget_and_explicit_zero(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(mock_llm, "OTLP_ENDPOINT", "")
    monkeypatch.setenv("MAP_TOOLS_TO_SANDBOX", "1")
    monkeypatch.setenv("SIMULATED_TTFT_MS", "0")
    monkeypatch.setenv("SIMULATED_ITL_MS", "5")
    corpus = tmp_path / "mapped.json"
    corpus.write_text(json.dumps({"sessions": [{
        "session_id": "mapped-1",
        "turns": [{"index": 0, "content": "", "input_tokens": 12, "output_tokens": 4,
                   "tool_calls": [{"name": "bash", "arguments": {"command": "true"},
                                   "mapped_command": ["python3", "-c", "print('x' * 200)"]}]}],
    }]}), encoding="utf-8")
    edges = tmp_path / "edges.jsonl"
    port = _free_port()
    threading.Thread(target=serve, kwargs={
        "host": "127.0.0.1", "port": port, "corpus_path": str(corpus),
        "mode": "turns", "timing": "humaneval-vllm-c1", "edges_path": str(edges),
    }, daemon=True).start()
    _wait_ready(port)
    _stream_deltas(port, "<!--replay-session:mapped-1--> run", trace_id="e" * 32)
    first = json.loads(edges.read_text(encoding="utf-8").splitlines()[-1])
    assert first["ttft_set_ms"] == 0
    assert first["decode_set_ms"] == 15
    assert first["streamed_chunks"] > 4
    assert 0 < first["stream_chunk_interval_ms"] < 5

    monkeypatch.setenv("SIMULATED_ITL_MS", "0")
    _stream_deltas(port, "<!--replay-session:mapped-1--> run", trace_id="f" * 32)
    second = json.loads(edges.read_text(encoding="utf-8").splitlines()[-1])
    assert second["ttft_set_ms"] == second["decode_set_ms"] == 0


def test_start_only_replay_advances_without_driver_turn_tags():
    """After turn 0, OpenClaw's internal model calls advance the session.

    The intermediary assistant-only turn terminates the segment: the mock
    never manufactures an OpenShell action solely to advance replay.  A
    subsequent model request must be caused by either a real tool result
    or a separately recorded client message (client-boundary mode).
    """
    session = {
        "session_id": "start-only-1",
        "turns": [
            {"index": 0, "content": "first", "output_tokens": 3, "tool_calls": [{"name": "lookup"}]},
            {"index": 1, "content": "thinking", "output_tokens": 3, "tool_calls": []},
            {"index": 2, "content": "final", "output_tokens": 3, "tool_calls": []},
        ],
    }
    index = ReplayIndex({"sessions": [session], "by_id": {"start-only-1": session}})
    payload = {"messages": [{"role": "user", "content": "<!--replay-session:start-only-1--> go"}]}
    first = index.resolve(payload, "turns", trace_id="a" * 32)
    assert first["turn_seq"] == 0 and len(first["tool_calls"]) == 1
    second = index.resolve({"messages": [{"role": "tool", "content": "ok"}]}, "turns", trace_id="a" * 32)
    assert second["turn_seq"] == 1
    assert second["synthetic_continuation"] is False
    assert second["recorded_tool_calls"] == 0
    assert second["tool_calls"] == []
    assert second["finish_reason"] == "stop"
    # The next client message (new trace) resumes at the recorded boundary.
    third = index.resolve(
        {"messages": [{"role": "user", "content": "<!--replay-session:start-only-1--><!--replay-client-turn:2--> go"}]},
        "turns", trace_id="c" * 32,
    )
    assert third["turn_seq"] == 2 and third["tool_calls"] == []


def test_parse_traceparent():
    tid, pid = parse_traceparent("00-" + "a" * 32 + "-" + "b" * 16 + "-01")
    assert tid == "a" * 32 and pid == "b" * 16
    assert parse_traceparent(None) is None
    assert parse_traceparent("garbage") is None


def _one_session_index():
    session = {
        "session_id": "S1",
        "turns": [
            {"index": i, "output_tokens": 4, "input_tokens": 10,
             "content": f"turn {i}", "tool_calls": []}
            for i in range(3)
        ],
    }
    return ReplayIndex({"sessions": [session], "by_id": {"S1": session}})


def test_turn_seq_resets_per_trace_run():
    """turn_seq must restart at 0 for each agentic run (trace_id), not accumulate.

    Guards the cluster scenario where mock-direct/openclaw/shell and repeated reps
    all hit ONE shared mock pod; without per-trace keying rep 2 would start
    'exhausted' and layers would steal each other's turns.
    """
    idx = _one_session_index()
    payload = {"messages": [{"role": "user", "content": "x"}]}

    run_a = "a" * 32
    seqs_a = [idx.resolve(payload, "turns", trace_id=run_a)["turn_seq"] for _ in range(3)]
    assert seqs_a == [0, 1, 2]

    # A brand-new run (new trace) on the SAME single session restarts at 0.
    run_b = "b" * 32
    r0 = idx.resolve(payload, "turns", trace_id=run_b)
    assert r0["turn_seq"] == 0 and not r0["exhausted"]

    # mock-direct-style: each request its own trace -> always turn 0 (net floor).
    for _ in range(3):
        assert idx.resolve(payload, "turns", trace_id=("c" * 31 + str(_)))["turn_seq"] == 0

    # No traceparent -> fall back to session_id counter (sequential advance).
    idx2 = _one_session_index()
    seqs_none = [idx2.resolve(payload, "turns", trace_id=None)["turn_seq"] for _ in range(2)]
    assert seqs_none == [0, 1]


def test_tagged_turn_request_keeps_prefill_key():
    """Session-turn requests carry an explicit turn tag and still need a run key."""
    idx = _one_session_index()
    payload = {
        "messages": [{
            "role": "user",
            "content": "REPLAY_SESSION_ID=S1\nREPLAY_TURN_INDEX=0\n<!--replay-turn:0-->\ndo the task",
        }],
    }
    result = idx.resolve(payload, "turns", trace_id="r" * 32)
    assert result["turn_seq"] == 0
    assert result["prefill_key"] == "r" * 32


def test_tagged_turn_tool_result_terminates_current_turn():
    """A tool result must not cause the same tagged tool call to repeat."""
    idx = _one_session_index()
    payload = {
        "messages": [
            {"role": "user", "content": "REPLAY_SESSION_ID=S1\nREPLAY_TURN_INDEX=0"},
            {"role": "assistant", "tool_calls": [{"id": "call_0"}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "recorded result"},
        ],
    }
    result = idx.resolve(payload, "turns", trace_id="t" * 32)
    assert result["turn_seq"] == 0
    assert result["tool_calls"] == []
    assert result["tool_result_continuation"] is True


# --------------------------------------------------------------------------- #
# Per-turn edge recorder + skew-free G[i] + correlation (server integration).  #
# --------------------------------------------------------------------------- #

def _synthetic_corpus(path: Path) -> str:
    sid = "syn-agentic-001"
    corpus = {
        "sessions": [{
            "session_id": sid,
            "user_prompt": "do the task",
            "gateway_text": "done thanks bye",
            "turns": [
                {"index": 0, "output_tokens": 5, "input_tokens": 100,
                 "content": "hello world here now", "duration_ms": 30000.0,
                 "tool_calls": [{"id": "call_0", "name": "bash",
                                 "arguments": {"command": "ls"}, "recorded_result": "ok"}]},
                {"index": 1, "output_tokens": 3, "input_tokens": 120,
                 "content": "done thanks bye", "duration_ms": 5000.0, "tool_calls": []},
                {"index": 2, "output_tokens": 0, "input_tokens": 0,
                 "content": "", "duration_ms": 0.0, "tool_calls": []},  # phantom
            ],
        }]
    }
    path.write_text(json.dumps(corpus), encoding="utf-8")
    return sid


def test_per_turn_edges_timing_and_correlation(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(mock_llm, "OTLP_ENDPOINT", "")  # no external export in tests
    corpus = tmp_path / "syn.json"
    sid = _synthetic_corpus(corpus)
    edges = tmp_path / "edges.jsonl"
    port = _free_port()

    thread = threading.Thread(
        target=serve,
        kwargs={"host": "127.0.0.1", "port": port, "corpus_path": str(corpus),
                "mode": "turns", "timing": "humaneval-vllm-c1", "edges_path": str(edges)},
        daemon=True,
    )
    thread.start()
    _wait_ready(port)

    trace_id = "c" * 32
    prompt = f"<!--replay-session:{sid}-->\ndo the task"
    # Simulate the agentic loop: 3 sequential model calls, same trace, distinct parent spans.
    for turn in range(3):
        parent = f"{turn:016x}"
        raw = json.dumps({"model": "replay", "stream": True,
                          "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=raw,
            headers={"Content-Type": "application/json",
                     "traceparent": f"00-{trace_id}-{parent}-01"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()

    recs = [
        json.loads(line)
        for line in edges.read_text().splitlines()
        if line.strip()
    ]
    assert len(recs) == 3
    recs.sort(key=lambda r: r["turn_seq"])

    # Correlation: monotonic turn_seq, shared trace_id, per-turn parent span echoed.
    assert [r["turn_seq"] for r in recs] == [0, 1, 2]
    assert all(r["trace_id"] == trace_id for r in recs)
    assert [r["parent_span_id"] for r in recs] == [f"{i:016x}" for i in range(3)]
    assert all(r["session_id"] == sid for r in recs)

    # Turn 0 is a tool call; turn 1 is text; turn 2 is the phantom guard.
    assert recs[0]["n_tool_calls"] >= 1 and recs[0]["finish_reason"] == "tool_calls"
    assert recs[1]["n_tool_calls"] == 0 and recs[1]["finish_reason"] == "stop"
    assert recs[2]["phantom"] is True
    assert recs[2]["decode_set_ms"] == 0.0

    # Timing derives from the profile, not duration_ms (30000ms recorded).
    assert recs[0]["ttft_set_ms"] == 51.0
    assert recs[0]["decode_set_ms"] == round(4 * 16.8, 3)
    assert recs[0]["ttft_measured_ms"] >= 45.0            # sleep only adds time
    assert recs[0]["decode_measured_ms"] >= 60.0          # ~4*16.8
    assert recs[0]["recorded_duration_ms"] == 30000.0     # kept as reference only
    assert all(r["t_recv_ns"] <= r["t_body_read_ns"] <= r["t_first_emit_ns"] for r in recs)
    assert all(r["t_recv_wall_ns"] <= r["t_body_read_wall_ns"] for r in recs)

    # Skew-free inter-turn gap G[i] is computable and non-negative (single clock).
    g0 = recs[1]["t_recv_ns"] - recs[0]["t_end_emit_ns"]
    g1 = recs[2]["t_recv_ns"] - recs[1]["t_end_emit_ns"]
    assert g0 >= 0 and g1 >= 0
