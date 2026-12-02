"""Every experiment backend is rendered from a template at the commit being run."""

from __future__ import annotations

from pathlib import Path

import pytest

from trace_replay_sim.backend_manifest import (
    ManifestRenderError,
    assert_owned_manifest,
    render_backend_manifest,
    resource_names,
)
from trace_replay_sim.backend_registry import (
    DEFAULT_BACKENDS,
    BackendConfigurationError,
    load_backends,
    resolve_backends,
)

ROOT = Path(__file__).parents[1]


def resolved():
    return resolve_backends(
        load_backends(None), prefix="aharush", namespace="aharush-agentic-cpu"
    )


def render(spec, **overrides):
    return render_backend_manifest(
        ROOT / spec.manifest,
        prefix="aharush",
        namespace="aharush-agentic-cpu",
        node="diadochos-hqxzk-gpu-h100-lljhv",
        **overrides,
    )


@pytest.mark.parametrize("workload", sorted(DEFAULT_BACKENDS))
def test_every_registry_backend_deploys_from_its_template(workload):
    spec = resolved()[workload]
    assert spec.deployment_mode == "managed"
    assert (ROOT / spec.manifest).exists()
    text = render(spec)
    assert_owned_manifest(
        text, prefix="aharush", deployment=spec.name, service=spec.service
    )
    assert spec.name in resource_names(text)


def test_no_backend_override_may_keep_an_existing_deployment(tmp_path):
    manifest = tmp_path / "backends.json"
    manifest.write_text(
        '{"backends": {"software_engineering_qa": {"deployment_mode": "existing"}}}',
        encoding="utf-8",
    )
    with pytest.raises(BackendConfigurationError, match="'existing'"):
        load_backends(manifest)


def test_the_node_selector_follows_the_requested_control_node():
    text = render(DEFAULT_BACKENDS["customer_support_ops"])
    assert "kubernetes.io/hostname: diadochos-hqxzk-gpu-h100-lljhv" in text
    assert "${" not in text


def test_appworld_binds_the_configured_data_claim():
    spec = DEFAULT_BACKENDS["personal_assistant"]
    text = render(spec, appworld_data_claim="customer-appworld-data")
    assert "claimName: customer-appworld-data" in text
    assert "aharush-appworld-data" not in text


def test_an_unsafe_claim_name_is_refused():
    spec = DEFAULT_BACKENDS["personal_assistant"]
    with pytest.raises(ManifestRenderError, match="safe manifest value"):
        render(spec, appworld_data_claim="bad name\n  extra: value")


def test_an_unbound_placeholder_is_refused(tmp_path):
    template = tmp_path / "backend.yaml"
    template.write_text("metadata:\n  name: ${PREFIX}-x-${MISSING}\n", encoding="utf-8")
    with pytest.raises(ManifestRenderError, match="unbound placeholders: MISSING"):
        render_backend_manifest(
            template, prefix="aharush", namespace="ns", node="node-1"
        )


def test_a_foreign_object_name_is_refused(tmp_path):
    template = tmp_path / "backend.yaml"
    template.write_text(
        "apiVersion: v1\nkind: Service\nmetadata:\n  name: someone-else\n"
        "spec:\n  selector:\n    app: someone-else\n",
        encoding="utf-8",
    )
    text = render_backend_manifest(
        template, prefix="aharush", namespace="ns", node="node-1"
    )
    with pytest.raises(ManifestRenderError, match="outside the aharush- prefix"):
        assert_owned_manifest(
            text, prefix="aharush", deployment="aharush-x", service="aharush-x"
        )


def test_a_manifest_that_mounts_another_source_is_refused(tmp_path):
    template = tmp_path / "backend.yaml"
    template.write_text(
        "apiVersion: v1\nkind: Service\nmetadata:\n  name: aharush-x\n"
        "spec:\n  selector:\n    app: aharush-x\n"
        "---\napiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: aharush-x\n"
        "spec:\n  template:\n    spec:\n      volumes:\n        - name: source\n"
        "          configMap:\n            name: aharush-other-src\n",
        encoding="utf-8",
    )
    text = render_backend_manifest(
        template, prefix="aharush", namespace="ns", node="node-1"
    )
    with pytest.raises(ManifestRenderError, match="expected aharush-x-src"):
        assert_owned_manifest(
            text, prefix="aharush", deployment="aharush-x", service="aharush-x"
        )
