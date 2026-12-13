# Hermes replay integration

This integration connects a Hermes API gateway to the replay driver and adds
agent-native lifecycle telemetry. Hermes sends model requests to the
run-scoped mock service. Its replay MCP server resolves each recorded tool call
and invokes the selected workload backend with the saved arguments. No live
model endpoint or model credential is configured.

The bundled observer plugin records sanitized hook events. It excludes prompts,
request and response bodies, tool arguments, and tool results. Automatic title
generation is disabled in `replay-config.json` so auxiliary title calls do not
consume mock responses from the recorded trajectory.

## Build the image

From the repository root, build the multi-platform image locally:

```sh
podman build --pull=always --all-platforms \
  --build-arg HERMES_BASE_IMAGE=nousresearch/hermes-agent:main \
  -f integrations/hermes/Dockerfile \
  --manifest localhost/agentic-performance-lab-hermes:local \
  integrations/hermes
```

The base image defaults to upstream `nousresearch/hermes-agent:main`. Pin it by
digest for repeatable builds. Before running on a cluster, make the image
available to the target nodes and update the `image` fields in
`k8s/hermes-cluster.yaml` to the image reference they can pull.

Build the minimal Python image used by the OpenShell sandbox to send the
workload-backend request:

```sh
podman build --pull=always --all-platforms \
  -f integrations/hermes/sandbox.Dockerfile \
  --manifest localhost/agentic-performance-lab-hermes-sandbox:local \
  integrations/hermes
```

Make this second image available to the OpenShell sandbox node as well. It
contains only the standard-library backend request helper.

## Configure the attached agent

`attached-agent.example.json` shows the Hermes API adapter, API-key Secret,
ConfigMap endpoint rebind, and telemetry path. The gateway reads
`/opt/data/config.yaml`; the controller temporarily changes `model.base_url` to
the run's mock Service and restores it after collection. The initial
`http://mock-llm.invalid/v1` endpoint fails closed if the controller does not
rebind it.

The replay MCP subprocess explicitly receives the OpenShell and workload
backend settings it needs. At startup it validates that the model URL points
to a mock Service in the configured namespace and resource prefix. This lets
each run use a unique mock Service without pinning the Hermes Deployment to a
single run.

The example `k8s/hermes-cluster.yaml` expects the following resources to exist
before the Deployment starts:

- A Secret named `trace-replay-hermes-api` with an `api-server-key` entry.
- An OpenShell client TLS Secret named `openshell-client-tls` with
  `ca.crt`, `tls.crt`, and `tls.key` entries.
- The OpenShell gateway at the configured service endpoint.
- A local-scratch workspace PVC named `trace-replay-workspace-pvc` that the
  OpenShell sandbox can mount.
- The workload backend Service named `trace-replay-tau2-backend` for the
  customer-support Tau2 example.

The example includes the zero-replica mock Deployment template and a Jaeger
Deployment. The replay controller creates run-scoped mock resources from that
template. The MCP server sends each saved workload request to the Tau2 backend
by running the helper inside the named OpenShell sandbox. Sandbox creation
installs a run-specific OpenShell policy that permits only `POST /execute` to
the selected backend Service from the helper's Python interpreter. A missing
sandbox or a failed sandbox command fails the tool call; the Hermes pod does
not fall back to calling the backend directly.

## Adapt and render the manifests

The sample namespace and resource prefix are `agentic-performance-lab` and
`trace-replay`. Before applying the manifests, update the Hermes and sandbox
images, namespace, OpenShell endpoint and workspace, PVC name, backend Service,
and `TRACE_REPLAY_NODE` to match the authorized cluster and run profile. Keep
the run resource prefix unique and short enough that the controller's derived
Kubernetes names fit DNS-label limits. Do not put API keys or TLS private keys
in the ConfigMap or image.

Render the example locally:

```sh
kubectl kustomize integrations/hermes
```

Review the rendered resources and create the prerequisite Secret and local
workspace PVC in their respective namespaces before applying. Set bounded
resource requests and limits appropriate for the target cluster. The Hermes
Deployment uses a writable 2 GiB `emptyDir` for its configuration and telemetry;
the OpenShell workspace is a separate PVC.
