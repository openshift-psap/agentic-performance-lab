# Benchmark profile examples

These profiles use placeholder resource names, the bundled replay corpus, and
plan mode. Copy an example to an ignored location such as
`results/local-profiles/` before filling in your cluster or fleet details.

- `swe-check.json` plans one SWE trace and its task image.
- `predeploy-agents.json` and `attached-predeploy.json` show how to prepare a
  four-workload fleet and benchmark those same assigned slots later. When
  switching the predeploy profile to execute, set
  `"arguments": {"--deployment-only": true}`.
- `attached-agents.json` points at an existing OpenClaw Deployment and Service.
- `adopt-running.json` discovers a matching Deployment through Kubernetes. Its
  plan reads the cluster to resolve the fleet.
- `fresh-agents.json` plans a new fleet. `mixed-warm.json` shows resume settings
  for an already prepared fleet. Set its output directory to the original run
  and supply the existing node-to-PVC mapping if you use ReadWriteOnce.

The four-slot deploy examples use separate workspace directories on a shared
claim on one node. Check that your OpenShell gateway supports that layout.

Set the agent token environment variables named by the copied profile before
executing an attached run. Set `run.mode` to `execute` only after checking the
plan and preparing the selected workloads and backends.
