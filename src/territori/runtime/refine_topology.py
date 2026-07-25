#!/usr/bin/env python3
"""Rifinisce un Excel V13 esistente con finestre, critico e verificatore rigido."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path.cwd()

from generatore_territori.export import export_topology_map  # noqa: E402
from generatore_territori.export.topology_map import PALETTE  # noqa: E402
from generatore_territori.input import load_legacy_territory_output  # noqa: E402
from generatore_territori.refinement import RefinerConfig, refine_assignment  # noqa: E402
from generatore_territori.topology import (  # noqa: E402
    TopologyValidationError,
    analyze_assignment,
    assert_release_topology,
    build_topology_graph,
)
from generatore_territori.validation import (  # noqa: E402
    assess_residual_quality,
    load_residual_decision_rules,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_legacy_module(path: Path) -> Any:
    name = "generatore_territori_v13_for_adaptive_refinement"
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Impossibile caricare il motore V13: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def _groups(assignment: np.ndarray) -> tuple[list[int], list[list[int]]]:
    members: dict[int, list[int]] = {}
    for row, group in enumerate(assignment):
        members.setdefault(int(group), []).append(int(row))
    order = sorted(members)
    return order, [members[group] for group in order]


def _labels(output: Any) -> dict[int, str]:
    labels: dict[int, str] = {}
    summary = output.summary
    source_column = "Blocco di pianificazione"
    if {"Territorio", source_column}.issubset(summary.columns):
        for _, row in summary.iterrows():
            labels[int(row["Territorio"]) - 1] = str(row[source_column])
    for group in output.special_groups:
        labels.setdefault(group, "Territorio speciale: eccezione geografica preesistente")
    return labels


def _enrich_audit(entries: Sequence[Any], data: Any) -> list[dict[str, Any]]:
    payload = []
    for entry in entries:
        item = entry.to_dict()
        item["moved_addresses"] = [
            str(data.loc[row, "Indirizzo completo"]) for row in entry.moved_rows
        ]
        changes = item.get("details", {}).get("changes", [])
        for change in changes:
            row = int(change["row"])
            change["address"] = str(data.loc[row, "Indirizzo completo"])
            change["families"] = int(data.loc[row, "N. famiglie"])
            change["from_territory_number"] = int(change["from"]) + 1
            change["to_territory_number"] = int(change["to"]) + 1
        payload.append(item)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--territories-xlsx", required=True, type=Path)
    parser.add_argument(
        "--output-excel",
        type=Path,
        default=PROJECT_ROOT / "private_outputs/passo_d/Territori_rifiniti_passo_d.xlsx",
    )
    parser.add_argument(
        "--output-map",
        type=Path,
        default=PROJECT_ROOT / "private_outputs/passo_d/topology_refined_v13.html",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=PROJECT_ROOT / "private_outputs/passo_d/refinement_report_v13.json",
    )
    parser.add_argument(
        "--output-log",
        type=Path,
        default=PROJECT_ROOT / "private_outputs/passo_d/refinement_runtime_v13.txt",
    )
    parser.add_argument("--max-iterations", type=int, default=16)
    parser.add_argument(
        "--time-limit",
        type=float,
        default=0.0,
        help=(
            "Limite di parete in secondi; 0 lo disabilita (default ripetibile). "
            "Usare max-iterations come budget deterministico."
        ),
    )
    parser.add_argument("--strict", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--audit-only",
        action="store_true",
        help="Misura lo stato iniziale senza proporre né esportare modifiche.",
    )
    mode.add_argument(
        "--export-only",
        action="store_true",
        help="Non rifinisce: verifica ed esporta l'assegnazione fornita.",
    )
    parser.add_argument("--no-automatic-special", action="store_true")
    parser.add_argument(
        "--protected-rows",
        type=Path,
        help="JSON con lista di righe che il rifinitore non può spostare.",
    )
    parser.add_argument(
        "--quality-baseline-report",
        type=Path,
        help=(
            "Report JSON della baseline comune usato per misurare la riduzione "
            "delle unità prioritarie."
        ),
    )
    parser.add_argument(
        "--residual-decisions",
        type=Path,
        help="Regole JSON esplicite per eccezioni e blocchi di qualità dati.",
    )
    parser.add_argument(
        "--comparison-xlsx",
        type=Path,
        help="Output precedente usato come layer grezzo nel confronto mappa.",
    )
    parser.add_argument(
        "--history-report",
        action="append",
        type=Path,
        default=[],
        help="Report di rifinitura precedente da includere nella storia cumulativa.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    phase_times: dict[str, float] = {}
    data_dir = args.data_dir.resolve()
    territories_xlsx = args.territories_xlsx.resolve()
    files = {
        "census": data_dir / "Censimento_corretto_v13.xlsx",
        "config": data_dir / "config_missaglia_v13.json",
        "graph": data_dir / "rete_pedonale_missaglia_v13.graphml",
        "geocoding_cache": data_dir / "geocodifica_cache_v13.sqlite",
        "walking_cache": data_dir / "distanze_pedonali_v13.npz",
        "territories_xlsx": territories_xlsx,
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"File reali mancanti: {missing}")

    phase = time.perf_counter()
    legacy = _load_legacy_module(PACKAGE_ROOT / "runtime/legacy_engine.py")
    config = legacy.load_config(files["config"])
    data, corrections, duplicate_audit, stats, warnings = legacy.prepare_input(
        files["census"],
        "Master indirizzi",
        config,
    )
    data, geocode_audit, geocode_warnings = legacy.assign_coordinates(
        data,
        config,
        legacy.Settings(),
        files["geocoding_cache"],
    )
    warnings.extend(geocode_warnings)
    xy, _ = legacy.projected_xy(data["lat"].to_numpy(float), data["lon"].to_numpy(float))
    data["_x"] = xy[:, 0]
    data["_y"] = xy[:, 1]
    output = load_legacy_territory_output(data, territories_xlsx)
    labels = _labels(output)
    forced_planning_audit: list[dict[str, Any]] = []
    forced_attachments = legacy.apply_forced_address_attachments(
        output.assignment,
        labels,
        output.special_groups,
        config,
        data,
        xy,
        forced_planning_audit,
    )
    comparison_output = (
        None
        if args.comparison_xlsx is None
        else load_legacy_territory_output(data, args.comparison_xlsx.resolve())
    )
    walking_model = legacy.build_walking_model(
        data,
        files["graph"],
        files["walking_cache"],
        legacy.Settings(),
        files["config"],
        refresh=False,
    )
    topology_graph = build_topology_graph(xy, data["Via"], data["Civico"])
    weights = data["N. famiglie"].to_numpy(int)
    phase_times["load_and_reconcile_s"] = time.perf_counter() - phase

    protected_rows: tuple[int, ...] = ()
    if args.protected_rows is not None:
        protected_payload = json.loads(args.protected_rows.resolve().read_text(encoding="utf-8"))
        raw_rows = protected_payload.get("rows", protected_payload) if isinstance(protected_payload, dict) else protected_payload
        if not isinstance(raw_rows, list):
            raise ValueError("--protected-rows deve contenere una lista JSON o {\"rows\": [...]}")
        protected_rows = tuple(sorted({int(row) for row in raw_rows}))

    phase = time.perf_counter()
    initial_report = analyze_assignment(
        output.assignment,
        topology_graph,
        weights=weights,
        walking_distances_m=walking_model.distances_m,
        target_families=150,
        special_groups=output.special_groups,
    )
    history_reports: list[dict[str, Any]] = []
    history_audit: list[dict[str, Any]] = []
    for history_path in args.history_report:
        resolved_history = history_path.resolve()
        history_payload = json.loads(resolved_history.read_text(encoding="utf-8"))
        accepted_history = [
            item
            for item in history_payload.get("audit", [])
            if item.get("outcome") == "accepted"
        ]
        history_audit.extend(accepted_history)
        history_reports.append(
            {
                "path": str(resolved_history),
                "sha256": _sha256(resolved_history),
                "accepted": len(accepted_history),
                "refinement": history_payload.get("refinement", {}),
            }
        )

    if args.audit_only or args.export_only:
        refined_assignment = output.assignment.copy()
        final_report = initial_report
        refinement_summary = {
            "mode": "audit-only" if args.audit_only else "export-only",
            "initial_error_vector": initial_report.error_vector.to_dict(),
            "final_error_vector": initial_report.error_vector.to_dict(),
            "iterations": 0,
            "accepted": len(history_audit),
            "rejected": 0,
            "cycle_rejections": 0,
            "visited_states": len(history_audit) + 1,
            "stop_reason": "audit-only" if args.audit_only else "export-only",
            "history_reports": len(history_reports),
            "forced_attachments": forced_attachments,
        }
        audit = history_audit if args.export_only else []
        refined_special = frozenset(output.special_groups)
    else:
        def group_validator(rows: Sequence[int], group: int, special: bool) -> tuple[bool, str]:
            if special:
                return True, ""
            valid = legacy.refinement_group_valid(
                rows,
                group,
                set(),
                weights,
                xy,
                walking_model,
                110,
                200,
            )
            return valid, f"territorio {group + 1} non supera i limiti pedonali legacy"

        refined = refine_assignment(
            output.assignment,
            topology_graph,
            weights=weights,
            walking_distances_m=walking_model.distances_m,
            special_groups=output.special_groups,
            protected_rows=protected_rows,
            special_labels={
                group: labels[group]
                for group in output.special_groups
                if group in labels
            },
            config=RefinerConfig(
                maximum_iterations=args.max_iterations,
                time_limit_s=None if args.time_limit <= 0 else args.time_limit,
                allow_automatic_special_regions=not args.no_automatic_special,
            ),
            group_validator=group_validator,
        )
        refined_assignment = refined.assignment
        final_report = refined.final_report
        refinement_summary = refined.summary()
        refinement_summary["forced_attachments"] = forced_attachments
        audit = _enrich_audit(refined.audit, data)
        refined_special = refined.special_groups
        labels.update(refined.special_labels)
    phase_times["analysis_and_refinement_s"] = time.perf_counter() - phase

    approved = True
    rigid_reason = "OK"
    try:
        assert_release_topology(final_report)
    except TopologyValidationError as error:
        approved = False
        rigid_reason = str(error)

    baseline_vector: Mapping[str, Any] | Any = initial_report.error_vector
    if args.quality_baseline_report is not None:
        baseline_payload = json.loads(
            args.quality_baseline_report.resolve().read_text(encoding="utf-8")
        )
        topology_payload = baseline_payload.get(
            "final_topology",
            baseline_payload.get("initial_topology", baseline_payload),
        )
        baseline_vector = topology_payload.get("error_vector", topology_payload)
    decision_rules = (
        ()
        if args.residual_decisions is None
        else load_residual_decision_rules(args.residual_decisions.resolve())
    )
    quality = assess_residual_quality(
        baseline_vector,
        final_report,
        rules=decision_rules,
        address_for_row=lambda row: str(data.loc[row, "Indirizzo completo"]),
    )
    quality_payload = quality.to_dict()
    anomaly_assessments = {
        item.anomaly_index: item.to_dict() for item in quality.items
    }

    source_hashes = {name: _sha256(path) for name, path in sorted(files.items())}
    optional_sources = {
        "comparison_xlsx": args.comparison_xlsx,
        "quality_baseline_report": args.quality_baseline_report,
        "residual_decisions": args.residual_decisions,
        "protected_rows": args.protected_rows,
    }
    for name, raw_path in optional_sources.items():
        if raw_path is not None:
            source_hashes[name] = _sha256(raw_path.resolve())
    report_payload = {
        "dataset": {
            **stats,
            "families_assigned": int(weights.sum()),
            "rows_assigned": len(refined_assignment),
            "cross_zone_duplicate_audit_rows": len(duplicate_audit),
            "source_sha256": source_hashes,
        },
        "refinement": refinement_summary,
        "rigid_verification": {"approved": approved, "reason": rigid_reason},
        "quality_assessment": quality_payload,
        "initial_topology": initial_report.to_dict(),
        "final_topology": final_report.to_dict(),
        "audit": audit,
        "history_reports": history_reports,
        "protected_rows": list(protected_rows),
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if not args.audit_only:
        phase = time.perf_counter()
        order, groups = _groups(refined_assignment)
        if order != list(range(len(order))):
            raise RuntimeError(f"ID territorio non contigui dopo la rifinitura: {order}")
        blocks = [labels.get(group, "Rifinitura adattiva verificata") for group in order]
        planning_audit = list(forced_planning_audit)
        planning_audit.extend([
            {
                "Azione": f"Rifinitura adattiva: {item['kind']}",
                "Dettaglio": item["reason"],
                "Risultato": (
                    f"{item['outcome']}; vettore "
                    f"{item['before_vector']} → {item['after_vector']}"
                ),
            }
            for item in audit
            if item["outcome"] == "accepted"
        ])
        planning_audit.append(
            {
                "Azione": "Riepilogo rifinitore adattivo",
                "Dettaglio": f"{refinement_summary['accepted']} modifiche accettate",
                "Risultato": (
                    f"{refinement_summary['initial_error_vector']} → "
                    f"{refinement_summary['final_error_vector']}"
                ),
            }
        )
        planning_audit.append(
            {
                "Azione": "Copertura residui prioritari",
                "Dettaglio": (
                    f"riduzione grezza {quality.raw_reduction_percent:.3f}%; "
                    f"copertura revisionata {quality.reviewed_coverage_percent:.3f}%"
                ),
                "Risultato": (
                    f"baseline={quality.baseline_priority_units}; "
                    f"finale={quality.final_priority_units}; "
                    f"azionabili={quality.actionable_units}; "
                    f"eccezioni={quality.accepted_exception_units}; "
                    f"dati bloccati={quality.data_quality_blocked_units}; "
                    f"target90={quality.target_90_met}; target95={quality.target_95_met}"
                ),
            }
        )
        for item in quality.items:
            if item.status == "actionable":
                continue
            planning_audit.append(
                {
                    "Azione": f"Residuo classificato · {item.status}",
                    "Dettaglio": "; ".join(item.addresses) or item.street,
                    "Risultato": f"{item.rule_id}: {item.reason}",
                }
            )
        generation = legacy.GenerationResult(
            data=data,
            groups=groups,
            group_blocks=blocks,
            model=walking_model,
            corrections=corrections,
            duplicate_audit=duplicate_audit,
            geocode_audit=geocode_audit,
            planning_audit=planning_audit,
            warnings=warnings,
            stats=dict(stats),
        )
        verification_settings = legacy.Settings(strict_topology=args.strict)
        legacy.verify_result(generation, verification_settings)
        args.output_excel.parent.mkdir(parents=True, exist_ok=True)
        summary = legacy.export_excel(generation, args.output_excel, verification_settings)
        cells = legacy.territory_voronoi_cells(data, groups, list(PALETTE))
        previous_source = comparison_output or output
        previous_cells = legacy.territory_voronoi_cells(
            data,
            previous_source.groups,
            list(PALETTE),
        )
        routes = {
            group: legacy.route_order(rows, walking_model)[0]
            for group, rows in enumerate(groups)
        }
        movement_details: dict[int, list[dict[str, Any]]] = {}
        for item in audit:
            if item["outcome"] != "accepted":
                continue
            movement = {
                "kind": item["kind"],
                "reason": item["reason"],
                "before_vector": item["before_vector"],
                "after_vector": item["after_vector"],
            }
            for change in item.get("details", {}).get("changes", []):
                movement_details.setdefault(int(change["row"]), []).append(movement)
        export_topology_map(
            data,
            refined_assignment,
            topology_graph,
            final_report,
            args.output_map,
            cells=cells,
            route_orders=routes,
            # Il layer precedente può essere la baseline grezza anche quando
            # l'assegnazione corrente viene soltanto finalizzata/esportata.
            previous_assignment=previous_source.assignment,
            previous_cells=previous_cells,
            movement_details=movement_details,
            anomaly_assessments=anomaly_assessments,
            special_groups=refined_special,
            title="V16 · confronto prima/dopo rifinitura adattiva",
        )
        legacy.write_log(
            generation,
            summary,
            args.output_log,
            files["census"],
            verification_settings,
            config,
        )
        phase_times["verified_exports_s"] = time.perf_counter() - phase

        report_payload["artifacts"] = {
            "excel": {
                "path": str(args.output_excel.resolve()),
                "sha256": _sha256(args.output_excel),
            },
            "map": {
                "path": str(args.output_map.resolve()),
                "sha256": _sha256(args.output_map),
            },
        }
        args.output_report.write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    phase_times["total_s"] = time.perf_counter() - started
    runtime_lines = [
        "RIFINITURA TOPOLOGICA ADATTIVA V13",
        *(f"- {name}: {value:.6f}" for name, value in phase_times.items()),
        f"- rigid_approved: {approved}",
        f"- report_sha256: {_sha256(args.output_report)}",
    ]
    if not args.audit_only:
        runtime_lines.extend(
            [
                f"- excel_sha256: {_sha256(args.output_excel)}",
                f"- map_sha256: {_sha256(args.output_map)}",
            ]
        )
    args.output_log.parent.mkdir(parents=True, exist_ok=True)
    with args.output_log.open("a", encoding="utf-8") as stream:
        stream.write("\n" + "\n".join(runtime_lines) + "\n")
    print(
        json.dumps(
            {
                "refinement": refinement_summary,
                "rigid_verification": {"approved": approved, "reason": rigid_reason},
                "quality_assessment": {
                    "raw_reduction_percent": quality.raw_reduction_percent,
                    "reviewed_coverage_percent": quality.reviewed_coverage_percent,
                    "actionable_units": quality.actionable_units,
                    "target_90_met": quality.target_90_met,
                    "target_95_met": quality.target_95_met,
                },
                "report": str(args.output_report.resolve()),
                "excel": None if args.audit_only else str(args.output_excel.resolve()),
                "map": None if args.audit_only else str(args.output_map.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 2 if args.strict and not approved else 0


if __name__ == "__main__":
    raise SystemExit(main())
