"""Tests for the experiment template renderer."""

from __future__ import annotations

import pytest

from experiment.templating import render


def test_render_preserves_adapter_bytes_between_heredoc_lines() -> None:
    rendered = render("openshell_swe_ssh_adapter.sh", adapter="const a = 1;\n")
    assert rendered == (
        "mv /opt/openshell/bin/ssh /opt/openshell/bin/ssh-real\n"
        "cat > /opt/openshell/bin/ssh <<'TRACE_REPLAY_SWE_SSH_ADAPTER'\n"
        "const a = 1;\n"
        "\n"
        "TRACE_REPLAY_SWE_SSH_ADAPTER\n"
        "chmod 755 /opt/openshell/bin/ssh\n"
    )


def test_render_rejects_unreplaced_placeholder() -> None:
    with pytest.raises(ValueError, match="unrendered placeholder"):
        render("openshell_swe_ssh_adapter.sh")
