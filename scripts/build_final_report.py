from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_PATH = ROOT / "docs" / "final_report.md"
OUTPUT_PATH = ROOT / "docs" / "final_report.pdf"
SUMMARY_PATH = ROOT / "outputs" / "summary.json"
PLACEHOLDER_PATTERN = re.compile(r"\{\{[^}]+\}\}")


def escape_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline_markup(text: str) -> str:
    text = escape_text(text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def validate_markdown_source(markdown_text: str) -> None:
    match = PLACEHOLDER_PATTERN.search(markdown_text)
    if match is not None:
        raise ValueError(f"Unresolved placeholder found in report source: {match.group(0)}")


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    idx = start
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        parts = [cell.strip() for cell in lines[idx].strip().strip("|").split("|")]
        rows.append(parts)
        idx += 1
    if len(rows) >= 2 and all(set(cell.replace(" ", "")) <= {"-"} for cell in rows[1]):
        rows = [rows[0]] + rows[2:]
    return rows, idx


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_chart(summary_path: Path) -> Drawing:
    data = load_summary(summary_path)
    q_curve = data["training_curves"]["q_learning"]
    ucb_curve = data["training_curves"]["ucb_router"]
    width = 500
    height = 220
    margin = 36
    chart = Drawing(width, height)

    all_values = q_curve + ucb_curve
    min_value = min(all_values)
    max_value = max(all_values)
    span = max(max_value - min_value, 1.0)

    def point(index: int, total: int, value: float) -> tuple[float, float]:
        x = margin + index * (width - 2 * margin) / max(total - 1, 1)
        y = margin + ((value - min_value) / span) * (height - 2 * margin)
        return x, y

    def line_for(values: list[float], color: colors.Color) -> PolyLine:
        pts = [point(i, len(values), value) for i, value in enumerate(values)]
        flat: list[float] = []
        for x, y in pts:
            flat.extend([x, y])
        poly = PolyLine(flat)
        poly.strokeColor = color
        poly.strokeWidth = 1.5
        return poly

    chart.add(
        Line(
            margin,
            margin,
            margin,
            height - margin,
            strokeColor=colors.HexColor("#94a3b8"),
        )
    )
    chart.add(
        Line(
            margin,
            margin,
            width - margin,
            margin,
            strokeColor=colors.HexColor("#94a3b8"),
        )
    )
    chart.add(line_for(q_curve, colors.HexColor("#2563eb")))
    chart.add(line_for(ucb_curve, colors.HexColor("#dc2626")))
    chart.add(
        String(
            margin,
            height - 16,
            "Training reward by episode",
            fontSize=11,
            fillColor=colors.HexColor("#111827"),
        )
    )
    chart.add(
        String(
            width - 150,
            height - 18,
            "q_learning",
            fontSize=9,
            fillColor=colors.HexColor("#2563eb"),
        )
    )
    chart.add(
        String(
            width - 150,
            height - 32,
            "ucb_router",
            fontSize=9,
            fillColor=colors.HexColor("#dc2626"),
        )
    )
    chart.add(
        String(margin, 8, "episodes", fontSize=9, fillColor=colors.HexColor("#111827"))
    )
    chart.add(
        String(
            8, height / 2, "reward", fontSize=9, fillColor=colors.HexColor("#111827")
        )
    )
    return chart


def make_architecture_figure() -> Drawing:
    width = 500
    height = 220
    drawing = Drawing(width, height)

    def box(
        x: int, y: int, w: int, h: int, label: str, fill_color: str, sublabel: str
    ) -> None:
        rect = Rect(x, y, w, h, rx=8, ry=8)
        rect.fillColor = colors.HexColor(fill_color)
        rect.strokeColor = colors.HexColor("#334155")
        rect.strokeWidth = 1
        drawing.add(rect)
        drawing.add(
            String(
                x + w / 2,
                y + h - 18,
                label,
                fontSize=11,
                fillColor=colors.white,
                textAnchor="middle",
            )
        )
        drawing.add(
            String(
                x + w / 2,
                y + 14,
                sublabel,
                fontSize=8,
                fillColor=colors.white,
                textAnchor="middle",
            )
        )

    def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
        drawing.add(
            Line(
                x1, y1, x2, y2, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5
            )
        )

    box(20, 130, 95, 50, "Task Generator", "#d97706", "benchmark_tasks")
    box(145, 130, 95, 50, "Environment", "#b45309", "state + rewards")
    box(270, 130, 95, 50, "Policy Layer", "#7c3aed", "Q / UCB")
    box(395, 130, 85, 50, "Workers", "#059669", "search / quick / deep")
    box(395, 50, 85, 50, "Verifier", "#dc2626", "verify")
    box(145, 40, 105, 50, "Training Loop", "#1d4ed8", "train + eval")
    box(270, 40, 95, 50, "Outputs", "#475569", "json / svg / pdf")

    arrow(115, 155, 145, 155)
    arrow(240, 155, 270, 155)
    arrow(365, 155, 395, 155)
    arrow(437, 130, 437, 100)
    arrow(395, 75, 250, 75)
    arrow(250, 75, 250, 130)
    arrow(250, 65, 270, 65)

    drawing.add(
        String(
            20,
            205,
            "System architecture diagram",
            fontSize=12,
            fillColor=colors.HexColor("#111827"),
        )
    )
    drawing.add(
        String(
            20,
            15,
            "Planner/router/workers/verifier flow with training and outputs",
            fontSize=9,
            fillColor=colors.HexColor("#334155"),
        )
    )
    return drawing


def format_interval(interval: dict[str, float]) -> str:
    return f"[{interval['low']:.4f}, {interval['high']:.4f}]"


def policy_display_name(policy_name: str) -> str:
    labels = {
        "random": "Random",
        "q_learning": "Double Q-learning",
        "ucb_router": "UCB contextual routing",
    }
    return labels.get(policy_name, policy_name.replace("_", " ").title())


def format_percentage(value: float) -> str:
    return f"{value * 100:.2f}%"


def make_results_table(summary_path: Path, styles) -> Table:
    summary = load_summary(summary_path)
    aggregate = summary.get("aggregate", {})
    stats = aggregate.get("statistics", {})
    rows = [["Policy", "Mean reward", "95% CI", "Success rate", "95% CI", "Avg. steps", "95% CI"]]
    for policy_name in ("random", "q_learning", "ucb_router"):
        payload = summary["evaluation"][policy_name]
        policy_stats = stats.get(policy_name, {})
        rows.append(
            [
                policy_display_name(policy_name),
                f"{float(payload['mean_reward']):.4f}",
                format_interval(policy_stats["mean_reward_ci"]) if "mean_reward_ci" in policy_stats else "-",
                format_percentage(float(payload["success_rate"])),
                format_interval(policy_stats["success_rate_ci"]) if "success_rate_ci" in policy_stats else "-",
                f"{float(payload['average_steps']):.2f}",
                format_interval(policy_stats["average_steps_ci"]) if "average_steps_ci" in policy_stats else "-",
            ]
        )
    table = Table(
        [
            [Paragraph(inline_markup(cell), styles["ReportBody"]) for cell in row]
            for row in rows
        ],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("LEADING", (0, 0), (-1, -1), 10.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_results_highlights(summary_path: Path) -> list[str]:
    summary = load_summary(summary_path)
    evaluation = summary["evaluation"]
    aggregate = summary.get("aggregate", {})
    seeds = aggregate.get("seeds", [summary["config"].get("seed", 0)])
    random_payload = evaluation["random"]
    q_payload = evaluation["q_learning"]
    ucb_payload = evaluation["ucb_router"]
    best_policy_name = max(
        ("q_learning", "ucb_router"),
        key=lambda name: float(evaluation[name]["mean_reward"]),
    )
    best_payload = evaluation[best_policy_name]
    q_curve = list(summary["training_curves"]["q_learning"])
    ucb_curve = list(summary["training_curves"]["ucb_router"])
    return [
        f"The aggregate run covers {len(seeds)} fixed training seeds and records seed-level variation in the generated summary artifact.",
        f"Double Q-learning improves mean reward by {float(q_payload['mean_reward']) - float(random_payload['mean_reward']):.4f} points over the random baseline and raises success rate by {format_percentage(float(q_payload['success_rate']) - float(random_payload['success_rate']))}.",
        f"UCB contextual routing improves mean reward by {float(ucb_payload['mean_reward']) - float(random_payload['mean_reward']):.4f} points over the random baseline and raises success rate by {format_percentage(float(ucb_payload['success_rate']) - float(random_payload['success_rate']))}.",
        f"{policy_display_name(best_policy_name)} achieves the strongest aggregate mean reward at {float(best_payload['mean_reward']):.4f} with an average of {float(best_payload['average_steps']):.2f} steps.",
        f"The aggregate learning curves remain distinct: double Q-learning averages {mean(q_curve[:20]):.4f} over the first 20 episodes and {mean(q_curve[-20:]):.4f} over the last 20, while UCB routing averages {mean(ucb_curve[:20]):.4f} and {mean(ucb_curve[-20:]):.4f} over the same windows.",
    ]


def build_flowables() -> list:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#111827"),
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#111827"),
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#111827"),
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBullet",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            leftIndent=14,
            firstLineIndent=0,
            bulletIndent=0,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportCode",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=8.8,
            leading=11,
            leftIndent=6,
            spaceBefore=3,
            spaceAfter=6,
        )
    )

    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8")
    validate_markdown_source(markdown_text)
    lines = markdown_text.splitlines()
    flowables = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].rstrip()
        stripped = line.strip()

        if not stripped:
            idx += 1
            continue

        if stripped.startswith("```"):
            idx += 1
            code_lines: list[str] = []
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            flowables.append(Preformatted("\n".join(code_lines), styles["ReportCode"]))
            idx += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1:
                flowables.append(Paragraph(inline_markup(text), styles["ReportTitle"]))
            elif level == 2:
                flowables.append(
                    Paragraph(inline_markup(text), styles["ReportHeading1"])
                )
            else:
                flowables.append(
                    Paragraph(inline_markup(text), styles["ReportHeading2"])
                )
            idx += 1
            continue

        if stripped.startswith("- "):
            flowables.append(
                Paragraph(
                    inline_markup(stripped[2:].strip()),
                    styles["ReportBullet"],
                    bulletText="-",
                )
            )
            idx += 1
            continue

        if stripped.startswith("|"):
            table_rows, next_idx = parse_table(lines, idx)
            if len(table_rows) >= 2:
                table = Table(
                    [
                        [
                            Paragraph(inline_markup(cell), styles["ReportBody"])
                            for cell in row
                        ]
                        for row in table_rows
                    ],
                    hAlign="LEFT",
                )
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                            ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                            ("LEADING", (0, 0), (-1, -1), 10.5),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                flowables.append(table)
                flowables.append(Spacer(1, 6))
                idx = next_idx
                continue

        paragraph_lines = [stripped]
        idx += 1
        while idx < len(lines):
            candidate = lines[idx].rstrip()
            candidate_stripped = candidate.strip()
            if not candidate_stripped or candidate_stripped.startswith(
                ("#", "- ", "```", "|")
            ):
                break
            paragraph_lines.append(candidate_stripped)
            idx += 1
        paragraph_text = " ".join(paragraph_lines)
        flowables.append(Paragraph(inline_markup(paragraph_text), styles["ReportBody"]))
        if "The PDF version embeds a generated architecture figure" in paragraph_text:
            flowables.append(Spacer(1, 4))
            flowables.append(make_architecture_figure())
            flowables.append(Spacer(1, 8))
        if "The PDF version includes the same learning-curve view as an embedded figure" in paragraph_text:
            flowables.append(Spacer(1, 4))
            flowables.append(make_chart(SUMMARY_PATH))
            flowables.append(Spacer(1, 8))
        if "The benchmark table below is generated directly from `outputs/summary.json`." in paragraph_text:
            flowables.append(Spacer(1, 4))
            flowables.append(make_results_table(SUMMARY_PATH, styles))
            flowables.append(Spacer(1, 8))
        if "Key observations from the aggregated run are listed below." in paragraph_text:
            for bullet in build_results_highlights(SUMMARY_PATH):
                flowables.append(
                    Paragraph(
                        inline_markup(bullet),
                        styles["ReportBullet"],
                        bulletText="-",
                    )
                )

    return flowables


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawRightString(
        doc.pagesize[0] - doc.rightMargin, 0.5 * inch, f"Page {doc.page}"
    )
    canvas.restoreState()


def main() -> int:
    if not MARKDOWN_PATH.exists():
        raise FileNotFoundError(f"Missing report markdown: {MARKDOWN_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing summary artifact: {SUMMARY_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.8 * inch,
    )
    story = build_flowables()
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
