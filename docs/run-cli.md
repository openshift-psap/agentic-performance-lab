# Run CLI cheat sheet

Two entry points:

| Command | Use it for |
| --- | --- |
| `python3 scripts/run.py PROFILE` | everyday runs: one profile file + live panel |
| `python3 scripts/run_experiment.py ...` | the controller itself; every flag below still applies |

---

## 1. `run.py` takes one argument

```bash
python3 scripts/run.py mixed-warm                              # config/run-profiles/mixed-warm.json
python3 scripts/run.py config/run-profiles/mixed-warm.json     # or a path
```

That is the whole CLI: `run.py --help` shows nothing else. Everything a run needs is in the file — cluster, nodes, OpenShell, image, ownership, storage, mock topology, corpus, traces, run directory, and whether the fleet already exists. Section 9 is the schema.

Precedence inside that file, weakest to strongest: the derived defaults (section 9) → the file's own fields → the `arguments` escape hatch. A variable your shell already exported beats the file's environment (that is why an exported `KUBECONFIG` wins, and a relative one breaks `oc`).

---

## 2. Experiment shape

The trace allocation lives in `run.traces` (or `run.sessions`) in the profile; one trace runs on one agent slot, so that map is also the split across agents. The controller flags it becomes:

| Flag | Meaning |
| --- | --- |
| `--workload-plan LIST` | exact allocation, e.g. `personal_assistant=1,research_deep_search=1` |
| `--traces-per-workload N` | traces per workload when no explicit plan is given (default 5) |
| `--max-traces N` | cap the total queue after workload partitioning |
| `--trace-offset N` | skip N sessions per workload before selecting |
| `--require-traces N` | fail unless the final queue has exactly N traces |
| `--session-id ID` | run exactly one recorded session |
| `--session-ids A,B` | run several recorded sessions concurrently |
| `--agent-offset N` | shift queue positions onto later agent slots |
| `--agent-indices 1,3` | pin the selected traces to specific agent slots |
| `--retries N` | retries per trace (default 0) |
| `--client-gap-ms MS` | pause between recorded client messages |

`--agents` is derived from the trace count by `run.py`; the controller's own default is 20. To replay specific recorded sessions, list them in `run.sessions` and the workload split is read from the corpus.

---

## 3. Fleet lifecycle

| Flag | Meaning |
| --- | --- |
| `--deployment-only` | deploy agents and workspace wiring, warm the pool, then stop before trace Jobs |
| `--backends-only` | deploy and health-check the selected workload backends, then stop |
| `--plan` / `--execute` | write the plan only / actually run (`run.py` sets it from `run.mode`) |
| `--warm-pool-size N` | sandbox slots in the prewarm pool (default 10; `0` with `--attach-agent`) |
| `--reuse-agents` | reconcile existing owned agents instead of creating new ones |
| `--attach-agent FILE` | JSON manifest of already-running agents; the controller never deploys an agent or sandbox (all-or-nothing, cannot mix with newly deployed agents) |

---

## 4. Resume an owned partial fleet

| Flag | Meaning |
| --- | --- |
| `--resume-existing-run` | continue the fleet recorded under `run.out`; create only missing slots (`fleet.mode: "deploy"` with `reuse: true`) |
| `--reuse-existing-agent-prefix P` | optional escape hatch: full agent prefix when the fleet was built under another resource prefix |
| `--reuse-existing-workspace-prefix P` | optional escape hatch: workspace prefix, used together with the agent prefix |
| `--resume-preferred-node NODE` | node for missing slots; derived when `--nodes` names one node |
| `--skip-resume-agent-reconcile` | do not roll the existing agents to refresh their mock config; verify live routing instead |
| `--repair-backends` | re-apply workload backends even after traces were measured (requires resume) |

Resuming is a field: `"fleet": {"mode": "deploy", "reuse": true}`. The run directory in
`run.out` is the same one that created the fleet.

```bash
python3 scripts/run.py mixed-warm
```

The agent prefix, workspace prefix, placement node and shared workspace claim are all derived from `results/mixed-warm` and verified against the cluster. The run directory must be the same `run.out` that created the fleet: its path hash names all of them. Explicit prefixes remain as the escape hatch when the directory was moved or the fleet was built with a different `TRACE_REPLAY_RESOURCE_PREFIX`; a resume that finds no owned agents refuses rather than silently deploying a new fleet.

The fleet's workspace storage is resolved, not guessed. A shared `ReadWriteMany` claim is derived from the run path, so the run-scoped claim is reused when it exists and gateway-managed workspaces are used when it does not; pass `--workspace-pvc NAME` to name the claim explicitly. Per-node `ReadWriteOnce` claims cannot be derived, so a resume with `--workspace-access-mode ReadWriteOnce` must name one `--workspace-pvcs NODE=PVC` per target node.

Backend repair on resume is automatic while the run directory has no successful trace in `attempts.jsonl`; after that, `--repair-backends` is the explicit override. An unchanged source stamp makes the re-apply a no-op, so it only rolls when something really drifted.

---

## 5. Placement and storage

| Flag | Meaning |
| --- | --- |
| `--nodes A,B` | target nodes; agents assigned round-robin in this order |
| `--node A` | single-node shorthand |
| `--allow-cross-node` | let owned agents, Jobs and sandboxes schedule anywhere |
| `--workspace-pvc NAME` | owned RWX workspace claim (default: unique run-scoped name) |
| `--workspace-pvcs A=pvc-a,B=pvc-b` | explicit node→owned RWO claim map |
| `--workspace-storage-class SC` | StorageClass for workspace claims (empty: cluster default) |
| `--workspace-access-mode MODE` | `ReadWriteMany` (default) or `ReadWriteOnce` |
| `--allow-shared-workspace-pvc` | place several agent workspaces on one claim |

---

## 6. Namespaces, gateway, cluster access

| Flag | Meaning |
| --- | --- |
| `--namespace NS` | namespace for agents, Jobs and the mock |
| `--system-namespace NS` | namespace for run-scoped system objects (default `trace-replay`; the profile sets `example-benchmark`) |
| `--openshell-namespace NS` | namespace where the OpenShell gateway creates Sandboxes |
| `--openshell-gateway-endpoint URL` | gateway endpoint used by agents and workspace provisioning |
| `--openshell-client-secret NAME` | client TLS Secret in the gateway namespace |
| `--openshell-client-secret-namespace NS` | namespace holding that Secret (defaults to `--openshell-namespace`) |
| `--openshell-oidc-secret NAME` | optional Secret with the OpenShell CLI's `oidc_token.json` |
| `--openshell-oidc-secret-namespace NS` | namespace holding the OIDC Secret (defaults to the agent namespace) |
| `--kueue-namespace NS` | namespace with the Kueue admission webhook |
| `--kueue-webhook-service SVC` | Kueue webhook Service used for Job admission |
| `--kubeconfig PATH` | kubeconfig (defaults to `$KUBECONFIG` / standard `oc` config) |
| `--jaeger URL` | Jaeger read endpoint (default `http://127.0.0.1:16686`) |
| `--cluster-api-workers N` | max concurrent `oc` subprocesses (default 6) |
| `--cluster-retry-timeout S` | retry window for transient read-only cluster failures |
| `--cluster-retry-interval S` | delay between those retries |

For a gateway template that references `oidc_token.json`, set `openshell.oidc_secret`
and optionally `openshell.oidc_secret_namespace` in the profile, or include the
key in the existing client Secret. The JSON must contain `access_token`. The
controller copies the existing key into the run-owned client Secret without
logging it, and checks available expiration timestamps before agent deployment.
These checks do not verify the token signature or gateway authorization. Refresh
expired credentials through the configured identity provider. Never put token
contents in the profile or repository.

---

## 7. Backends and datasets

| Flag | Meaning |
| --- | --- |
| `--backend-manifest FILE` | override the built-in workload backend registry |
| `--swe-task-manifest FILE` | pinned SWE task metadata (repos, commits, images) |
| `--appworld` | legacy shortcut for an AppWorld-only allocation |
| `--appworld-endpoint URL` | explicit AppWorld tool endpoint |
| `--appworld-data DIR` | local dataset staged into the claim **only when the claim is empty** (default `../appworld-runtime/data`) |
| `--appworld-task-map FILE` | session→task mapping (default `../appworld-runtime/session-task-map.json`) |
| `--appworld-data-pvc NAME` | override the data claim; by default the claim the running backend mounts, else `<resource-prefix>-appworld-data` |
| `--skip-appworld-staging` | verify the claim and never write to it (customer-owned claim allowed) |

Selecting any `pa` trace declares the AppWorld dependency; the controller derives the claim and stages only when the dataset is missing. An explicit unprefixed claim is refused under strict ownership unless staging is skipped.

---

## 8. Load, sandbox limits, simulation

| Flag | Meaning |
| --- | --- |
| `--execution-workers N` | trace controllers issuing API calls concurrently (default: all agents) |
| `--job-dispatch-interval S` | minimum seconds between Job admissions (0 disables) |
| `--tool-cpu-ids LIST` | logical CPUs for SWE shell commands (empty: unrestricted) |
| `--tool-cgroup-quota CORES` | sandbox CPU limit, e.g. `0.5`, `2` (empty: unchanged) |
| `--tool-cgroup-period-us US` | `cpu.max` period used to derive cores (default 100000) |
| `--simulated-ttft MS` | simulated time-to-first-token, overrides calibrated timing |
| `--simulated-itl MS` | simulated inter-token latency, overrides calibrated timing |

---

## 9. The profile file

Everything a run pins is **one file**: `config/run-profiles/<name>.json`. The
name is the argument to `run.py`; a path works too. It is declarative — you
name the deployment and the experiment, not the flags.

```json
{
  "schema": "trace-replay/profile/v2",
  "description": "free text",

  "cluster": {
    "kubeconfig": "/path/to/kubeconfig",
    "nodes": ["node-a"],
    "namespace": "acme-agents",
    "system_namespace": "acme-agents",
    "kueue": { "namespace": "acme-kueue", "webhook_service": "kueue-webhook-service" },
    "jaeger": null
  },

  "openshell": {
    "namespace": "acme-openshell",
    "gateway_endpoint": "https://acme-openshell.acme-openshell.svc:8080",
    "gateway_name": "acme-openshell",
    "client_secret": "openshell-client-tls",
    "cli_version": "0.1.3"
  },

  "agent_image": "quay.io/acme/openclaw-openshell@sha256:...",

  "ownership": {
    "prefix": "acme",
    "strict": true,
    "namespaces": ["acme-agents", "acme-openshell"],
    "external_sandbox_namespace": "acme-openshell"
  },

  "storage": {
    "class": "rook-cephfs-fast",
    "access_mode": "ReadWriteMany",
    "workspace_pvc": null,
    "allow_shared_pvc": true
  },

  "mock": { "topology": "shared" },

  "run": {
    "corpus": "data/replay.json",
    "traces": { "swe": 1, "pa": 1, "research": 1, "cust": 1 },
    "out": "results/mixed-warm",
    "warm_pool": null,
    "mode": "execute",
    "live": true
  },

  "fleet": { "mode": "deploy" },

  "arguments": {}
}
```

| Section | Meaning | Default |
| --- | --- | --- |
| `cluster.nodes` | nodes the fleet may land on, round-robin; one node under strict ownership | required |
| `cluster.namespace` / `system_namespace` | fleet + run-scoped objects | `system_namespace` = `namespace` |
| `cluster.kueue` | `{namespace, webhook_service}` for Job admission | controller defaults |
| `cluster.jaeger` | trace collector endpoint | none |
| `openshell.*` | sandbox gateway: namespace, endpoint, registry name, TLS secret (+ its namespace), optional OIDC Secret, CLI version | `cli_version`, `gateway_name`, `client_secret_namespace`, `oidc_secret`, `oidc_secret_namespace` optional |
| `agent_image` | agent image carrying the OpenShell client | required |
| `ownership.*` | resource prefix, strict mode, owned namespaces, external sandbox namespace | `strict` = `true`; external = openshell namespace |
| `storage.*` | storage class, access mode, existing claim, shared-claim allowance | `ReadWriteMany`, no shared claim |
| `mock.topology` | `shared`, `sidecar` (inside each agent) or `per_agent` | `shared` |
| `mock.ttft_ms` / `mock.itl_ms` | simulated time to first token and inter-token latency, in milliseconds; provide both | simulator's existing timing configuration |
| `run.corpus` | replay corpus | required |
| `run.traces` | `{workload: agent count}`, aliases `swe`/`pa`/`research`/`cust`; one trace per slot, so this is the split across agents | one of `traces`/`sessions` |
| `run.sessions` | explicit session ids instead of counts; workload split read from the corpus | — |
| `run.out` | run directory; also the fleet identity when resuming | `results/run-<timestamp>` |
| `run.warm_pool` | prewarmed sandbox slots | the agent count |
| `run.mode` | `execute` or `plan` (plan writes the deployment plan and stops) | `execute` |
| `run.live` | status panel (`false`: plain event lines) | `true` |
| `fleet.mode` | `deploy` (this run creates the agents), `agents` (you point at running ones), `discover` (the tool finds them) | `deploy` |
| `fleet.reuse` | continue the fleet recorded in `run.out` instead of creating one (`deploy` only) | `false` |
| `fleet.reconcile_agents` | roll existing agents on resume to refresh their mock config | `true` |
| `fleet.repair_backends` | re-apply workload backends even after the traces were measured | `false` |
| `fleet.agents` | the agents you point at: the whole fleet in `agents` mode; in `discover` mode, the agents to benchmark, with anything else discovery finds reported and left alone | — |
| `fleet.discover` | where to look: `namespace`, `name_prefix`, `label_selector`, `limit`, `probe`, `harness`, `model`, `token`, `rebind` | see §9.1 |
| `arguments` | escape hatch: raw controller flags, e.g. `{"--cluster-api-workers": 8}` | none |

Comments (`//` and `/* */`) are allowed. `config/run-profile.template.json` is
the full field-by-field template, including the two fleet modes you are not
using, commented out; copy it to `config/run-profiles/<name>.json` to start a
run. The profiles under `config/run-profiles/` are templates. Fill in your cluster and fleet values before executing them.

**Three ways to get a fleet.** `mode: "deploy"` creates the agents; `reuse: true` continues the fleet recorded in `run.out` instead, deriving its prefix, workspace prefix, node and shared claim from that path and refusing if it finds no owned agents. `mode: "agents"` points at agents this tool did not deploy. `mode: "discover"` finds them (see §9.1).

**Pointing at an agent.** Each entry names an existing Deployment and Service in the benchmark namespace. The controller checks the ready pod and its worker node. The profile launcher passes attachment details in memory. The standalone controller also accepts a user-supplied `--attach-agent` manifest. Use `"token_secret": {"name": "agent-auth", "key": "token"}` to reference an existing Secret in the benchmark namespace, or use `token_env` to read the token from the operator environment. Choose only one token source per agent. The controller must be allowed to read the referenced Secret; the driver references it directly. Rebinding requires a benchmark-owned Deployment and its mounted ConfigMap.

For agent-owned phase telemetry, set the optional `telemetry_file` to the
absolute observer JSONL path inside the agent container. For Hermes, it must
match the path configured through `TRACE_REPLAY_TELEMETRY_FILE`. After each
replay, the collector filters events to that replay's driver session IDs and
writes `data/shell/profile-v2/agent_profile.json`. This supplements the
existing Jaeger profile; it does not remove the current Jaeger collection
requirements. Hermes API Server requires bearer authentication, so set its
`API_SERVER_KEY` and provide the same value as the attached agent's `token`,
`token_env`, or `token_secret`.

### 9.1 Adopting agents that are already running

`fleet.mode=discover` answers "who is alive and what does it speak", so you do
not hand-write a record per agent. The `fleet.discover` block is where to look:

| Field | Meaning | Default |
| --- | --- | --- |
| `namespace` | namespace to search | `cluster.namespace` |
| `name_prefix` | keep Deployments whose name starts with this | any |
| `label_selector` | keep Deployments matching this selector | any |
| `limit` | stop after this many agents | all matches |
| `probe` | reach each endpoint and identify it | `true` |
| `harness` | force a wrapper instead of trusting the probe (`auto` = probe) | `auto` |
| `model` | force the model name | the wrapper's default, else the first served model |
| `token` | credential for probing and for the run | the agent's own ConfigMap |
| `rebind` | `none` (verify the current endpoint) or `restore` | `none` |

Discovery is read-only: it lists Deployments, Services and Pods in the
namespace, keeps a Deployment only if it has a ready replica **and** a running
pod labelled `app=<name>`, resolves the Service whose selector covers that pod
(falling back to the container port when there is none), and reads what the
agent already tells the cluster:

- the workspace from the container's `OPENSHELL_WORKSPACE` (or
  `OPENSHELL_FLEET_WORKSPACE`) — an in-cluster agent without one is refused,
  because the run could not reach its sandbox;
- the gateway token from the `openclaw.json` ConfigMap the Deployment mounts
  (`gateway.auth.token`) — a token in the profile wins;
- the model and the protocol by probing through `oc port-forward`: ask
  `/v1/models`, then send one one-token request down each wrapper's path. The
  first 2xx names the wrapper; the wrapper's own default model wins if the
  endpoint serves it.

A probe that gets `401` everywhere means the endpoint is alive and private,
which is what `token` is for. A probe that gets nothing is reported as
`no wrapper answered` — name the wrapper explicitly, or add an adapter.

`fleet.agents` entries are the agents this run measures. Discovery never adds to
them: one profile can adopt a labelled fleet it names in full, or search for one
by prefix, and the two do not merge behind your back.

Discovered agents are never rewritten by default. Execution requires a
`model_endpoint` even with `rebind: none`, so the controller can verify that
the live configuration points to the run's simulator. Discovery resolves those
fields from the Deployment it already reads: the ConfigMap that carries
`openclaw.json`, and the directory the gateway container itself names
(`OPENCLAW_CONFIG_DIR`, else `HOME`, else the path this tool's own manifests
render). An `openclaw` agent therefore resolves to

```json
{"configmap": "openclaw-02-config", "key": "openclaw.json",
 "path": "models.providers.*.baseUrl", "live_file": "/home/node/.openclaw/openclaw.json"}
```

An adopted agent whose config cannot be resolved that way (no ConfigMap
carrying `openclaw.json`, or a wrapper with no readable config) says why, and a
`rebind` that needs the field is refused at launch instead of at the first
trace.

Agents that discovery finds but `fleet.agents` does not name are printed on the
console while the run starts, one line per agent, with the exact entry to paste
into `fleet.agents`:

```
fleet: 2 agent(s) in acme-agents are not in fleet.agents: openclaw-02, openclaw-03
fleet: openclaw-02: paste into fleet.agents to benchmark it: {"name": "openclaw-02", ...,
  "model_endpoint": {...}} (add its token (in ConfigMap openclaw-02-config) or a token_env;
  benchmark-owned: rebind restore points it at this run's simulator)
```

They are not benchmarked: an agent the profile does not name must not change
what the run measures. The printed entry suggests `restore` for a
benchmark-owned Deployment, which the tool may rewire and put back, and `none`
for anything else, which runs only if it already points at this run's
simulator. The token is named by its source, never printed.

Use `restore` only for a benchmark-owned agent when its endpoint should be
temporarily changed and restored.

Wrappers, and what each one speaks:

| Wrapper | Protocol | Model baseline |
| --- | --- | --- |
| `openclaw` | OpenAI Responses (`/v1/responses`) | `openclaw/perf_agent` |
| `openai-compatible` | OpenAI chat completions (`/v1/chat/completions`) | `agent` |
| `hermes` | Hermes API Server Chat Completions (`/v1/chat/completions`) | `hermes-agent` |

The Hermes adapter uses port `8642` by default, identifies Hermes through
`/v1/capabilities`, and sends a run-scoped `X-Hermes-Session-Id` across client
turns. A different agent API can implement the abstract `AgentAdapter` in
`src/trace_replay_sim/harnesses.py`; the driver and discovery use the
registered adapter by name.

An adopted agent keeps its own configuration and workspace, so nothing is taken
on trust. Every workload's backend is checked (`verify_backends`: service,
deployment, rollout, contract), and every agent that is about to receive a trace
is checked against it: for SWE the OpenShell sandbox must run the pinned task
image and its workspace must hold the trace's base commit. Both checks run
before the queue starts, so a fleet that cannot run its queue is refused with
the agent and the reason, not with a failed trace Job.

Prepare the fleet with the exact trace assignment before running an attached SWE benchmark. The controller checks the task image, pinned checkout, command map, staged launchers, and sandbox access to the SWE backend. Attached SWE requires an unused workspace and `--retries 0`. The preflight reads the existing sandbox and reports mismatches before creating trace Jobs.

Use `--deployment-only` with a deploy profile to prepare a new benchmark fleet. Use an attach profile to benchmark that fleet after preparation. To allow a restart of an unhealthy managed backend before an attached run, explicitly set `"--repair-backends": true` in `arguments`. The controller verifies backend ownership before restarting it and rechecks its health before measurement.


## 10. Environment variables

| Variable | Effect |
| --- | --- |
| `KUBECONFIG` | cluster access; wins over the profile |
| `TRACE_REPLAY_RESOURCE_PREFIX` | prefix for every owned object (default `trace-replay`) |
| `TRACE_REPLAY_STRICT_OWNERSHIP` | `1` refuses any write outside owned namespaces/prefix |
| `TRACE_REPLAY_OWNED_NAMESPACES` | allowed namespaces under strict ownership |
| `TRACE_REPLAY_ALLOWED_NODE` / `_ALLOWED_NODES` | node allow-list |
| `TRACE_REPLAY_NODE` | single-node default |
| `TRACE_REPLAY_EXTERNAL_SANDBOX_NAMESPACE` | gateway namespace allowed under strict ownership |
| `TRACE_REPLAY_MOCK_TOPOLOGY` | `shared`, `sidecar` or `per_agent` mock placement |
| `TRACE_REPLAY_OPENCLAW_IMAGE` | agent image (must carry the OpenShell client) |
| `TRACE_REPLAY_OPENSHELL_CLI_VERSION` | OpenShell CLI version inside the agent |
| `TRACE_REPLAY_OPENSHELL_GATEWAY_NAME` | gateway registry name used by the agent |
| `TRACE_REPLAY_WORKSPACE_STORAGE_CLASS` / `_WORKSPACE_PVC` / `_WORKSPACE_ACCESS_MODE` / `_ALLOW_SHARED_WORKSPACE_PVC` | storage defaults |
| `TRACE_REPLAY_KUEUE_NAMESPACE` | Kueue webhook namespace |
| `TRACE_REPLAY_APPWORLD_DATA` / `_DATA_PVC` / `_TASK_MAP` / `_SKIP_APPWORLD_STAGING` | AppWorld inputs and reuse mode |
| `TRACE_REPLAY_OPEN_SHELL_TIMEOUT_SECONDS` | Sandbox exec timeout |
| `TRACE_REPLAY_REPLAY_CONTEXT_LENGTH` | replay prompt context budget |
| `NO_COLOR` | disable colour in the live panel |

Analysis-side variables (`THANOS_HOST`, `PROM_TOKEN`, `OTLP_ENDPOINT`, `MOCK_*`, `SIMULATED_*`, `SSE_*`) tune collection and the mock, not the run shape.

---

## 11. Recipes

A fresh deploy (copy the shipped profile, then set `"fleet": {"mode": "deploy"}`):

```bash
unset KUBECONFIG
python3 scripts/run.py mixed-warm
```

Continue the fleet in `results/mixed-warm`, adding the traces you want:

```bash
python3 scripts/run.py mixed-warm
```
`"fleet": {"mode": "deploy", "reuse": true, "reconcile_agents": false}`.

Plan only, no cluster changes: `"run": {"mode": "plan"}`.

One hand-picked session: replace `run.traces` with `"sessions": ["ebba346cd20a_23093e5d"]`.

Deploy agents and stop before trace Jobs: `"arguments": {"--deployment-only": true}`.

Adopt whatever is already running in a namespace and benchmark it (plan first —
`"run": {"mode": "plan"}` prints one `fleet:` line per agent and changes nothing):

```json
"run":   { "traces": {"research": 1, "cust": 1}, "mode": "plan" },
"fleet": { "mode": "discover", "discover": { "namespace": "acme-agents", "name_prefix": "hermes-" } }
```

Repair backends without touching agents:

```bash
python3 scripts/run_experiment.py --backends-only --workload-plan personal_assistant=1 --execute
```

---

## 12. Gotchas

- The shipped corpus has **one session per workload**; `research=2` (or any `X=2`) cannot be satisfied.
- A 4-agent run therefore needs all four workloads, so one **swe** trace — keep it on slot 1 (deploy it first) because a partial resume refuses to create or move SWE agents.
- `run.out` is the fleet identity: the path hash names the agent prefix, workspace prefix, mock service and claim, and resume derives all of them from it. Moving the directory means using `arguments` with the explicit prefix flags.
- `--deployment-only` (via `arguments`) writes `deployment_plan.json` and `warm_pool.json`, but no `experiment.json` and no analysis CSV — that is expected.
- `unset KUBECONFIG` before a profile-driven run, or export an absolute path.
- Runs never tear their fleet down; that is what makes resume possible.
