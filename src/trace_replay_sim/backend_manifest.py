"""Render workload backend manifests from the checked-in templates.

A run deploys its backends from this artifact only: the template at the commit
being run, rendered with the run's prefix, namespace, and node, applied, and
stamped with the source hash.  There is no "existing backend" path, so what
answers the replay is always the code at that commit.

The checks here are about structure, not documentation: every object in the
rendered manifest is inside the run's prefix, the Deployment and Service are
the ones the run will call, and the mounted source ConfigMap is the one the run
fills from this checkout.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

PLACEHOLDER = re.compile(r"\$\{([A-Z_]+)\}")
DOCUMENT_SEPARATOR = re.compile(r"^---\s*$", re.MULTILINE)
SAFE_VALUE = re.compile(r"^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$")


class ManifestRenderError(ValueError):
    """A backend template cannot be rendered into an owned, callable manifest."""


def render_backend_manifest(
    path: Path | str,
    *,
    prefix: str,
    namespace: str,
    node: str,
    appworld_data_claim: str | None = None,
    browsecomp_index_claim: str | None = None,
) -> str:
    """Bind the run's identity into one backend template."""
    template = Path(path).read_text(encoding="utf-8")
    values = {
        "PREFIX": prefix,
        "NAMESPACE": namespace,
        "NODE": node,
        "CLAIM_APPWORLD_DATA": appworld_data_claim or f"{prefix}-appworld-data",
        "CLAIM_BROWSECOMP_INDEX": browsecomp_index_claim or f"{prefix}-browsecompplus-index",
    }
    for name in sorted(values):
        if "${" + name + "}" in template:
            if not values[name]:
                raise ManifestRenderError(f"{path}: ${name} is required but empty")
            if not SAFE_VALUE.fullmatch(values[name]):
                raise ManifestRenderError(
                    f"{path}: ${name} is not a safe manifest value: {values[name]!r}"
                )
    rendered = template
    for name, value in values.items():
        rendered = rendered.replace("${" + name + "}", value)
    unresolved = sorted({match.group(1) for match in PLACEHOLDER.finditer(rendered)})
    if unresolved:
        raise ManifestRenderError(f"{path}: unbound placeholders: {', '.join(unresolved)}")
    return rendered


def resource_names(text: str) -> list[str]:
    """The metadata.name of every document in a rendered manifest."""
    names: list[str] = []
    for document in _documents(text):
        metadata = re.search(r"^metadata:\s*$", document, re.MULTILINE)
        if metadata is None:
            raise ManifestRenderError("manifest document has no metadata block")
        name = re.search(
            r"^  name:\s*([^\s#]+)\s*$", document[metadata.end():], re.MULTILINE
        )
        if name is None:
            raise ManifestRenderError("manifest document has no metadata.name")
        names.append(name.group(1))
    return names


def referenced_configmaps(text: str) -> set[str]:
    """ConfigMaps the pods mount -- the backend source must be one of them."""
    return set(re.findall(r"configMap:\s*\n\s*name:\s*([^\s#]+)", text))


def assert_owned_manifest(
    text: str, *, prefix: str, deployment: str, service: str
) -> None:
    """Refuse a manifest that does not deploy exactly what the run will call."""
    names = resource_names(text)
    foreign = sorted(name for name in names if not name.startswith(f"{prefix}-"))
    if foreign:
        raise ManifestRenderError(
            f"rendered manifest declares objects outside the {prefix}- prefix: "
            f"{', '.join(foreign)}"
        )
    for required in (deployment, service):
        if required not in names:
            raise ManifestRenderError(f"rendered manifest does not declare {required}")
    sources = referenced_configmaps(text)
    expected = f"{service}-src"
    if sources != {expected}:
        raise ManifestRenderError(
            f"rendered manifest mounts {sorted(sources) or ['no ConfigMap']}, "
            f"expected {expected}"
        )


def _documents(text: str) -> list[str]:
    return [part for part in DOCUMENT_SEPARATOR.split(text) if part.strip()]


def placeholders(path: Path | str) -> Mapping[str, int]:
    """Diagnostics for tests: which placeholders a template uses."""
    counts: dict[str, int] = {}
    for match in PLACEHOLDER.finditer(Path(path).read_text(encoding="utf-8")):
        counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return counts
