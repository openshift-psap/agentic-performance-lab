import json
from io import BytesIO

import pytest

from trace_replay_sim import driver
from trace_replay_sim.driver import RequestResult, drive_client_turns


def test_driver_cli_lists_registered_harnesses(capsys):
    with pytest.raises(SystemExit) as exit_info:
        driver.main(["--help"])

    assert exit_info.value.code == 0
    assert "{openclaw,openai-compatible,hermes}" in capsys.readouterr().out


def test_driver_ttft_uses_first_streamed_token_and_request_start(monkeypatch):
    stream = BytesIO(
        b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"second"}}]}\n\n'
        b'data: [DONE]\n\n'
    )
    timestamps = iter((1_100_000_000, 1_900_000_000))
    monkeypatch.setattr(driver.time, "perf_counter_ns", lambda: next(timestamps))

    ttft_ms, first_ns, events, _, phases = driver._read_sse_edges(
        stream, t_send_ns=1_000_000_000
    )

    assert ttft_ms == 100.0
    assert first_ns == 1_100_000_000
    assert events == 2
    assert phases["last_event_ns"] == 1_900_000_000


def test_run_one_records_replay_run_key_from_prompt(monkeypatch):
    class SuccessfulResponse(BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(
        driver.urllib.request,
        "urlopen",
        lambda request, timeout: SuccessfulResponse(b'{"choices":[]}'),
    )
    replay_run_key = "c" * 32

    result = driver.run_one(
        {"session_id": "s1"},
        layer="mock-direct",
        url="http://mock.invalid",
        model="replay",
        token="",
        timeout=1.0,
        stream=False,
        export_spans=False,
        prompt_override=f"REPLAY_RUN_KEY={replay_run_key}\nrun this trace",
    )

    assert result.ok
    assert result.replay_run_key == replay_run_key


def _result(**overrides):
    base = {
        "session_id": "s1",
        "layer": "shell",
        "ok": True,
        "status": 200,
        "error": "",
        "e2e_ms": 1.0,
        "ttft_ms": 0.5,
        "harness": "openclaw",
        "t_send_ns": 1,
        "t_first_ns": 2,
        "t_end_ns": 3,
        "t_send_wall_ns": 10,
        "trace_id": "trace",
    }
    base.update(overrides)
    return RequestResult(**base)


def test_drive_client_turns_sends_one_request_per_recorded_user_message(tmp_path, monkeypatch):
    corpus = tmp_path / "replay.json"
    corpus.write_text(json.dumps({
        "sessions": [{
            "session_id": "s1",
            "user_prompt": "open the ticket",
            "turns": [{"index": 0}, {"index": 1}, {"index": 2}],
            "client_events": [
                {"turn_index": 0, "content": "open the ticket"},
                {"turn_index": 2, "content": "close it"},
            ],
        }],
    }), encoding="utf-8")
    prompts: list[str] = []

    def fake_run_one(session, **kwargs):
        prompts.append(str(kwargs["prompt_override"]))
        return _result(response_id=f"resp-{len(prompts)}")

    monkeypatch.setattr(driver, "run_one", fake_run_one)

    summary = drive_client_turns(
        corpus=corpus,
        out_dir=tmp_path / "out",
        layer="shell",
        url="http://example.invalid",
        model="openclaw/perf_agent",
        token="",
        timeout=1.0,
        stream=False,
        export_spans=False,
    )

    assert len(prompts) == 2
    assert "<!--replay-client-turn:0-->" in prompts[0]
    assert "open the ticket" in prompts[0]
    assert "<!--replay-client-turn:2-->" in prompts[1]
    assert "close it" in prompts[1]
    assert summary["mode"] == "client-turns"
    assert summary["client_events"] == 2
    assert summary["turns"] == 2
    written = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert written["client_events"] == 2
    assert len((tmp_path / "out" / "requests.jsonl").read_text(encoding="utf-8").splitlines()) == 2
