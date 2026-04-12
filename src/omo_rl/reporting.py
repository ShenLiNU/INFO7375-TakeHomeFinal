from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _written = path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_svg_chart(path: Path, series: dict[str, list[float]], title: str) -> None:
    width = 900
    height = 420
    margin = 40
    all_values = [value for values in series.values() for value in values]
    min_value = min(all_values)
    max_value = max(all_values)
    span = max(max_value - min_value, 1.0)
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    def point(index: int, total: int, value: float) -> tuple[float, float]:
        x = margin + index * (width - 2 * margin) / max(total - 1, 1)
        y = height - margin - ((value - min_value) / span) * (height - 2 * margin)
        return x, y

    polylines: list[str] = []
    legend: list[str] = []
    for idx, (label, values) in enumerate(series.items()):
        pts = [point(i, len(values), value) for i, value in enumerate(values)]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        color = colors[idx % len(colors)]
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}" />'
        )
        legend.append(
            f'<text x="{margin}" y="{20 + idx * 18}" fill="{color}" font-size="12">{label}</text>'
        )

    svg = f"""<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\">
  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" />
  <text x=\"{margin}\" y=\"{height - 8}\" fill=\"#111827\" font-size=\"12\">episodes</text>
  <text x=\"{margin}\" y=\"{margin - 12}\" fill=\"#111827\" font-size=\"16\">{title}</text>
  <line x1=\"{margin}\" y1=\"{height - margin}\" x2=\"{width - margin}\" y2=\"{height - margin}\" stroke=\"#9ca3af\" />
  <line x1=\"{margin}\" y1=\"{margin}\" x2=\"{margin}\" y2=\"{height - margin}\" stroke=\"#9ca3af\" />
  {"".join(polylines)}
  {"".join(legend)}
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    _written = path.write_text(svg, encoding="utf-8")
