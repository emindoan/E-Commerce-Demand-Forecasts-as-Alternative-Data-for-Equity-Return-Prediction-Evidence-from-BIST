"""Serialization helpers for evaluator outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(payload, path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return destination


def write_markdown_summary(model_name, split_name, metrics, artifacts, path) -> Path:
    destination = Path(path)
    lines = [
        f"# Evaluation: {model_name} / {split_name}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for name, value in sorted(metrics.items()):
        rendered = (
            "NA"
            if value is None or (isinstance(value, float) and math.isnan(value))
            else f"{value:.6f}"
        )
        lines.append(f"| {name} | {rendered} |")
    lines.extend(["", "## Artifacts", ""])
    lines.extend(f"- `{artifact}`" for artifact in artifacts)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
