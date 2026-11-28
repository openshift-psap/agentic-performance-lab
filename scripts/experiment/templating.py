"""Render scripts and manifests shipped next to the experiment package.

Templates are plain text with ``{{name}}`` placeholders. Rendering replaces
each placeholder once and fails when a placeholder is left behind, so a
renamed or removed value cannot silently produce a broken script.
"""

from __future__ import annotations

from pathlib import Path

TEMPLATES = Path(__file__).with_name("templates")


def render(template_name: str, **values: object) -> str:
    template = (TEMPLATES / template_name).read_text(encoding="utf-8")
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", str(value))
    if "{{" in template:
        raise ValueError(f"unrendered placeholder in template {template_name}")
    return template
