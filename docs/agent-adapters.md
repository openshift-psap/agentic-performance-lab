# External agent adapters

The replay driver delegates protocol details to `AgentAdapter` implementations
in `src/trace_replay_sim/harnesses.py`. An adapter builds the request, sets
authentication and conversation headers, and may identify itself from a
capabilities response. The shared driver continues to measure request latency
and streamed events.

Agent-internal timings use a separate `AgentTelemetryAdapter`. An API adapter
can return its matching telemetry normalizer from `telemetry_adapter()`. This
keeps agent-specific lifecycle names at the integration edge while the profile
uses common measurements: context assembly, model call, response processing,
and tool execution.

## Hermes example

Hermes exposes read-only observer hooks for provider requests and tool calls.
`integrations/hermes/trace_replay_observer/__init__.py` records those hooks as
sanitized JSONL. It deliberately omits prompts, provider request/response
bodies, tool arguments, and tool results. The plugin is an installable Hermes
plugin directory at `integrations/hermes/trace_replay_observer`; its
`HermesExample` class registers only lifecycle callbacks, using Hermes's
non-blocking `on_tool_start` observer for tool timing. Configure
`TRACE_REPLAY_TELEMETRY_FILE` in the Hermes gateway environment. Copy the
plugin directory to `~/.hermes/plugins/trace-replay-observer` and enable it with
`hermes plugins enable trace-replay-observer`. Validate its manifest and
registration with `hermes plugins doctor integrations/hermes/trace_replay_observer`.
The documented hook API and lifecycle fields are described in the [Hermes Observer Hooks guide](
https://hermesagent.com/docs/developer-guide/observer-hooks).
The local upstream-based image recipe and replay configuration are in
[`integrations/hermes/README.md`](../integrations/hermes/README.md).

The Hermes API server requires bearer authentication. Set `API_SERVER_KEY` on
the Hermes side and provide the same value as `token`, `token_env`, or
`token_secret` in the attached-agent profile; the driver needs that token for
session continuity via `X-Hermes-Session-Id`.

For automatic collection during an attached-agent run, set the manifest's
`telemetry_file` to the same absolute path configured by
`TRACE_REPLAY_TELEMETRY_FILE` inside the Hermes pod. The collector reads that
file after the replay, keeps only events whose session IDs appear in the
driver's `requests.jsonl`, and writes the normalized profile to
`data/shell/profile-v2/agent_profile.json`. It preserves only those run-matched
source events at `data/shell/agent_telemetry.jsonl`. If `telemetry_file` is
omitted, this collection step is skipped.

This artifact supplements Jaeger when spans are available. When a valid
agent-native profile is collected, an empty Jaeger result does not prevent the
Hermes phase timings from being validated. Driver requests, cgroup resource
sampling, and workload-backend event collection still follow the normal replay
pipeline.

Run the shared normalizer on the resulting file:

```bash
python -m trace_replay_sim profile-agent-telemetry \
  --agent hermes \
  --events /path/to/hermes-observer.jsonl \
  --driver-requests results/run/traces/session/data/shell/requests.jsonl \
  --out results/hermes/agent-profile.json
```

Passing the replay's `requests.jsonl` selects only its run-scoped Hermes session
IDs. The plugin marks warmup turns from the replay's warmup marker, and the
normalizer excludes those turns even though they share the measured session ID.
Without the driver file, the command profiles every non-warmup session in the
observer file.

For Hermes, one normalized row represents one provider API request inside a
measured `pre_llm_call` / `post_llm_call` lifecycle. Requests outside that
lifecycle are ignored, which excludes background calls made by the long-lived
Hermes process after the replay request has completed. Rows use Hermes's
`api_request_id` as their unique `turn_id`.

The normalizer measures these intervals:

- `context_assembly_ms`: from the start of a measured Hermes turn, or completion of a tool,
  until the next provider request begins. This includes agent preparation and
  context construction; it is not CPU time attributed only to prompt building.
- `model_call_ms`: time spent in provider requests, bounded by the provider
  request hooks.
- `response_processing_ms`: provider response completion until the first tool
  dispatch or final turn completion.
- `tool_execution_ms`: the Hermes observer's per-tool duration, with status and
  tool name preserved in the tool-call output. The turn value sums individual
  calls, so parallel tool calls can make it larger than their wall-clock phase.

Normalized turns are sorted by provider-request start timestamp, not by the
agent-generated request ID. The exported `replay_index` carries that order into
the combined per-turn CSV's `replay_index` and `turn` columns and its five-turn
buckets.

Each saved workload tool request is dispatched with `openshell sandbox exec`.
The backend HTTP request is made by a helper process inside the OpenShell
sandbox. The run-specific policy permits that helper's Python interpreter to
send `POST /execute` only to the selected backend Service. A sandbox or command
failure fails the Hermes tool call; the bridge never falls back to a direct
backend request from the Hermes pod.

Events are correlated by the run-scoped Hermes session ID, enclosing turn ID,
API request ID, and tool call ID. The output profile retains the API request ID
as its per-row `turn_id`.
The observer writes both monotonic and wall-clock timestamps. Durations use the
monotonic clock; the wall-clock field supports joining the records to replay
requests. Missing phase boundaries remain `null` and carry a status instead of
being reported as zero.

## Adding another agent

Implement `AgentAdapter` for that agent's HTTP contract. If its runtime exposes
internal timing events, implement `AgentTelemetryAdapter` to validate and map
those events into `TurnMeasurement` rows, then return it from the API adapter's
`telemetry_adapter()` method. Keep event names, timestamps, and correlation IDs
agent-specific inside that adapter; the output profile schema stays shared.

An agent without internal hooks still works through the API adapter and retains
driver-side request/stream timings. Its internal phase measurements remain
unavailable rather than being inferred from end-to-end latency.

The experiment's cgroup sampler records a non-OpenClaw attached agent under
`agent_container.csv`, so CPU and memory reports identify the measured pod as
the agent container instead of labelling Hermes as an OpenClaw gateway.
