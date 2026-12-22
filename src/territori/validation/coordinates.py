from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any

import numpy as np

from territori.config import MunicipalityConfig
from territori.domain import CoordinateAssessment, CoordinateStatus
from territori.legacy_bridge import PreparedDataset


def _norm(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def assess_coordinates(
    prepared: PreparedDataset,
    config: MunicipalityConfig,
    assignment: np.ndarray | None = None,
) -> list[CoordinateAssessment]:
    data = prepared.data
    thresholds = config.payload.get("coordinate_quality", {})
    high_m = float(thresholds.get("same_street_neighbor_high_confidence_m", 250))
    suspicious_m = float(thresholds.get("same_street_suspicious_m", 1500))
    duplicate_limit = int(thresholds.get("duplicate_cross_street_limit", 2))
    bbox = config.payload["geography"]["service_bbox"]
    manual = {_norm(key) for key in config.payload["geography"].get("manual_coordinates", {})}
    explicit_data_blocks: dict[int, str] = {}
    for exception in config.payload.get("exceptions", []):
        if exception.get("status") != "data_quality_blocked":
            continue
        match = exception.get("match", {})
        for blocked_row in match.get("row_ids", []):
            explicit_data_blocks[int(blocked_row)] = str(exception.get("reason", "Dato bloccato dalla configurazione"))

    street_rows: dict[str, list[int]] = defaultdict(list)
    coordinate_streets: dict[tuple[float, float], set[str]] = defaultdict(set)
    for row in range(len(data)):
        street = _norm(data.loc[row, "Via"])
        street_rows[street].append(row)
        lat = float(data.loc[row, "lat"])
        lon = float(data.loc[row, "lon"])
        if isfinite(lat) and isfinite(lon):
            coordinate_streets[(round(lat, 7), round(lon, 7))].add(street)

    assessments: list[CoordinateAssessment] = []
    for row in range(len(data)):
        address = str(data.loc[row, "Indirizzo completo"])
        geocoding_address = (
            str(data.loc[row, "Indirizzo geocodifica"])
            if "Indirizzo geocodifica" in data.columns
            else address
        )
        street = str(data.loc[row, "Via"])
        lat = float(data.loc[row, "lat"]) if data.loc[row, "lat"] is not None else float("nan")
        lon = float(data.loc[row, "lon"]) if data.loc[row, "lon"] is not None else float("nan")
        reasons: list[str] = []
        status = CoordinateStatus.PLAUSIBLE
        confidence = 0.60
        approval = False
        action = "Nessuna"

        if not isfinite(lat) or not isfinite(lon):
            status = CoordinateStatus.MISSING
            confidence = 0.0
            reasons.append("Coordinata mancante o non numerica")
            approval = True
            action = "Fornire una coordinata verificata"
        elif not (
            bbox["min_lat"] <= lat <= bbox["max_lat"]
            and bbox["min_lon"] <= lon <= bbox["max_lon"]
        ):
            status = CoordinateStatus.INVALID
            confidence = 0.0
            reasons.append("Coordinata esterna al bounding box del comune")
            approval = True
            action = "Correggere la coordinata o ampliare esplicitamente il confine"
        elif row in explicit_data_blocks:
            status = CoordinateStatus.SUSPICIOUS
            confidence = 0.20
            reasons.append(explicit_data_blocks[row])
            approval = True
            action = "Verificare e approvare esplicitamente la coordinata prima della pubblicazione"
        elif _norm(geocoding_address) in manual or _norm(address) in manual:
            status = CoordinateStatus.VERIFIED
            confidence = 1.0
            reasons.append("Override manuale esplicito nella configurazione")
        else:
            peers = [item for item in street_rows[_norm(street)] if item != row]
            nearest = None
            if peers:
                delta = prepared.xy[peers] - prepared.xy[row]
                distances = np.sqrt(np.sum(delta * delta, axis=1))
                nearest = float(np.min(distances))
                if nearest <= high_m:
                    status = CoordinateStatus.HIGH_CONFIDENCE
                    confidence = 0.90
                    reasons.append(f"Civico della stessa via entro {nearest:.1f} m")
                elif nearest > suspicious_m:
                    status = CoordinateStatus.SUSPICIOUS
                    confidence = 0.25
                    reasons.append(
                        f"Nessun altro civico della stessa via entro {nearest:.1f} m"
                    )
                    approval = True
                    action = "Verificare manualmente geocodifica e denominazione della via"
                else:
                    reasons.append(f"Civico della stessa via più vicino a {nearest:.1f} m")
            else:
                reasons.append("Via rappresentata da un solo civico")
            streets_at_coordinate = coordinate_streets[(round(lat, 7), round(lon, 7))]
            if len(streets_at_coordinate) >= duplicate_limit:
                if status not in {CoordinateStatus.VERIFIED, CoordinateStatus.INVALID}:
                    status = CoordinateStatus.SUSPICIOUS
                    confidence = min(confidence, 0.35)
                    reasons.append(
                        "Coordinata condivisa da più denominazioni stradali: "
                        + ", ".join(sorted(streets_at_coordinate))
                    )
                    approval = True
                    action = "Verificare se si tratta di complesso reale, alias o geocodifica aggregata"

        assessments.append(
            CoordinateAssessment(
                row=row,
                address=address,
                street=street,
                latitude=None if not isfinite(lat) else lat,
                longitude=None if not isfinite(lon) else lon,
                status=status,
                confidence=round(confidence, 3),
                reasons=tuple(reasons),
                territory=None if assignment is None else int(assignment[row]) + 1,
                predicted_impact=(
                    "Può alterare connettività, distanze e territorio assegnato"
                    if approval
                    else "Nessun impatto critico previsto"
                ),
                recommended_action=action,
                human_approval_required=approval,
            )
        )
    return assessments


def coordinate_quality_summary(items: list[CoordinateAssessment]) -> dict[str, Any]:
    counts = {status.value: 0 for status in CoordinateStatus}
    for item in items:
        counts[item.status.value] += 1
    acceptable = counts["verified"] + counts["high_confidence"] + counts["plausible"]
    total = len(items)
    return {
        "total": total,
        "counts": counts,
        "acceptable_percent": round(100.0 * acceptable / total, 3) if total else 0.0,
        "human_review_required": sum(item.human_approval_required for item in items),
    }
