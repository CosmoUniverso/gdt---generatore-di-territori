from __future__ import annotations

from pathlib import Path
from typing import Any


def render_markdown_report(
    report: dict[str, Any],
    decision: dict[str, Any],
    coordinate_summary: dict[str, Any],
    autonomy: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> str:
    dataset = report.get("dataset", {})
    vector = report.get("final_topology", {}).get("error_vector", {})
    quality = report.get("quality_assessment", {})
    lines = [
        "# Generatore di Territori V16 — rapporto operativo",
        "",
        f"Stato: **{decision['status']}**",
        "",
        "## Integrità",
        "",
        f"- Famiglie assegnate: **{dataset.get('families_assigned')}** / {dataset.get('families_valid')}",
        f"- Unità assegnate: **{dataset.get('rows_assigned')}** / {dataset.get('rows_after_merge')}",
        f"- Territori: **{report.get('final_topology', {}).get('global_metrics', {}).get('territories')}**",
        "",
        "## Vettore lessicografico finale",
        "",
        "```json",
        __import__("json").dumps(vector, ensure_ascii=False, indent=2, sort_keys=True),
        "```",
        "",
        "## Autonomia e qualità dati",
        "",
        f"- Riduzione topologica grezza: **{quality.get('raw_reduction_percent', 0):.3f}%**",
        f"- Copertura revisionata: **{quality.get('reviewed_coverage_percent', 0):.3f}%**",
        f"- Unità senza intervento: **{autonomy.get('unit_percent', 0):.3f}%**",
        f"- Famiglie senza intervento: **{autonomy.get('family_percent', 0):.3f}%**",
        f"- Coordinate accettabili: **{coordinate_summary.get('acceptable_percent', 0):.3f}%**",
        f"- Casi coordinate da revisionare: **{coordinate_summary.get('human_review_required', 0)}**",
        f"- Residui azionabili: **{quality.get('actionable_units', 0)}**",
        "",
        "## Gate",
        "",
        "| Gate | Esito | Osservato | Atteso |",
        "|---|---:|---|---|",
    ]
    for gate in decision.get("gates", []):
        lines.append(
            f"| {gate['name']} | {'PASS' if gate['passed'] else 'FAIL'} | `{gate['observed']}` | {gate['expected']} |"
        )
    if comparison:
        lines += ["", "## Confronto baseline → candidato", "", "```json", __import__("json").dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True), "```"]
    lines += ["", "## Limiti residui", ""]
    items = quality.get("items", [])
    if not items:
        lines.append("- Nessun residuo classificato.")
    for item in items:
        lines.append(
            f"- **{item.get('status')} · {item.get('kind')}** — {item.get('reason')}"
        )
    lines += [
        "",
        "## Verdetto",
        "",
        "La generazione non è marcata PUBLISHABLE se anche un solo gate critico o di evidenza obbligatoria non è dimostrato.",
    ]
    return "\n".join(lines) + "\n"


def write_markdown_report(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
