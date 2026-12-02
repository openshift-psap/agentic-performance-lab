import base64
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from experiment import agent_manager


def _encoded(value):
    return base64.b64encode(json.dumps(value).encode()).decode()


def _jwt(expiry):
    body = base64.urlsafe_b64encode(json.dumps({"exp": expiry}).encode()).decode().rstrip("=")
    return f"header.{body}.signature"


class FakeCluster:
    namespace = "acme-agents"

    def __init__(self, *, template_requires_oidc=False, oidc_data=None, tls_oidc=None):
        self.template_requires_oidc = template_requires_oidc
        self.oidc_data = oidc_data or {}
        self.tls_data = {"tls.crt": "certificate", "tls.key": "key", "ca.crt": "ca"}
        if tls_oidc:
            self.tls_data["oidc_token.json"] = tls_oidc
        self.writes = []

    def json(self, args):
        if "deployment" in args:
            command = "cp /openshell-mtls/oidc_token.json /tmp/oidc" if self.template_requires_oidc else "exec gateway"
            return {"spec": {"template": {"spec": {"containers": [{"name": "gateway", "args": [command]}]}}}}
        if args[args.index("secret") + 1] == "tls":
            return {"type": "kubernetes.io/tls", "data": self.tls_data}
        return {"data": self.oidc_data}

    def run(self, args, check=False):
        return ""

    def upsert_owned_secret(self, namespace, value):
        self.writes.append((namespace, value))


def _copy(cluster, **kwargs):
    return agent_manager._ensure_openshell_client_secret(
        cluster, "acme-shell", "tls", "acme-owned-client", **kwargs
    )


def test_mtls_only_template_needs_no_oidc_secret():
    cluster = FakeCluster()
    assert _copy(cluster) == "acme-owned-client"
    assert "oidc_token.json" not in cluster.writes[0][1]["data"]


def test_oidc_secret_is_combined_with_tls_without_changing_source(monkeypatch):
    monkeypatch.setattr(agent_manager.time, "time", lambda: 1000)
    value = _encoded({"access_token": _jwt(2000), "expires_at": 2000})
    cluster = FakeCluster(template_requires_oidc=True, oidc_data={"oidc_token.json": value})
    _copy(cluster, oidc_secret="oidc", oidc_namespace="auth")
    data = cluster.writes[0][1]["data"]
    assert data["oidc_token.json"] == value
    assert data["tls.crt"] == "certificate"
    assert "oidc_token.json" not in cluster.tls_data


def test_source_tls_secret_can_already_contain_oidc(monkeypatch):
    monkeypatch.setattr(agent_manager.time, "time", lambda: 1000)
    value = _encoded({"access_token": _jwt(2000)})
    cluster = FakeCluster(template_requires_oidc=True, tls_oidc=value)
    _copy(cluster)
    assert cluster.writes[0][1]["data"]["oidc_token.json"] == value


def test_missing_required_oidc_stops_before_secret_write():
    cluster = FakeCluster(template_requires_oidc=True)
    with pytest.raises(RuntimeError, match="set openshell.oidc_secret"):
        _copy(cluster)
    assert not cluster.writes


def test_selected_secret_must_have_oidc_key():
    cluster = FakeCluster()
    with pytest.raises(RuntimeError, match="has no oidc_token.json key"):
        _copy(cluster, oidc_secret="oidc")
    assert not cluster.writes


@pytest.mark.parametrize("value,expected", [
    ({"access_token": _jwt(999), "expires_at": 2000}, "OIDC access token has expired"),
    ({"access_token": _jwt(2000), "expires_at": 999}, "OIDC token metadata has expired"),
    ({"access_token": ""}, "has no access_token"),
])
def test_invalid_token_is_rejected_before_secret_write(monkeypatch, value, expected):
    monkeypatch.setattr(agent_manager.time, "time", lambda: 1000)
    cluster = FakeCluster(oidc_data={"oidc_token.json": _encoded(value)})
    with pytest.raises(RuntimeError, match=expected):
        _copy(cluster, oidc_secret="oidc")
    assert not cluster.writes


def test_malformed_token_is_rejected_without_echoing_content():
    cluster = FakeCluster(oidc_data={"oidc_token.json": "private-not-base64"})
    with pytest.raises(RuntimeError, match="not valid base64-encoded JSON") as exc:
        _copy(cluster, oidc_secret="oidc")
    assert "private-not-base64" not in str(exc.value)
    assert not cluster.writes
