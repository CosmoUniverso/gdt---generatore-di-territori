"""Mappa Leaflet diagnostica con layer topologici separati."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from generatore_territori.topology.metrics import TopologyGraph, TopologyReport


PALETTE = (
    "#e6194b",
    "#3cb44b",
    "#d4b000",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#008c95",
    "#f032e6",
    "#6c9900",
    "#a34f56",
    "#008080",
    "#7650a8",
    "#9a6324",
    "#697000",
    "#800000",
    "#228a52",
    "#606000",
    "#a85e17",
    "#000075",
)


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _display(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _point_payload(
    data: pd.DataFrame,
    assignment: np.ndarray,
    graph: TopologyGraph,
    report: TopologyReport,
    previous_assignment: np.ndarray | None,
    movement_details: Mapping[int, Sequence[Mapping[str, Any]]] | None,
    anomaly_assessments: Mapping[int, Mapping[str, Any]] | None,
    special_groups: set[int],
) -> list[dict[str, Any]]:
    anomalies_by_row: dict[int, list[str]] = defaultdict(list)
    dispositions_by_row: dict[int, list[str]] = defaultdict(list)
    for index, anomaly in enumerate(report.anomalies):
        assessment = (anomaly_assessments or {}).get(index, {})
        disposition = str(assessment.get("status", "actionable"))
        for row in anomaly.row_ids:
            anomalies_by_row[int(row)].append(anomaly.kind)
            dispositions_by_row[int(row)].append(disposition)
    points: list[dict[str, Any]] = []
    for row in range(len(data)):
        support: dict[int, float] = defaultdict(float)
        for neighbor in graph.neighbors[row]:
            support[int(assignment[neighbor.row])] += neighbor.weight
        total_support = sum(support.values())
        own_support = support.get(int(assignment[row]), 0.0)
        principal_neighbors = [
            {"territory": group + 1, "support": round(value, 4)}
            for group, value in sorted(support.items(), key=lambda item: (-item[1], item[0]))[:4]
        ]
        current = int(assignment[row])
        previous = int(previous_assignment[row]) if previous_assignment is not None else current
        points.append(
            {
                "row": row,
                "lat": float(data.iloc[row]["lat"]),
                "lon": float(data.iloc[row]["lon"]),
                "territory": current + 1,
                "previous_territory": previous + 1,
                "address": _display(data.iloc[row].get("Indirizzo completo", f"Riga {row}")),
                "families": int(data.iloc[row].get("N. famiglie", 0)),
                "zone": _display(data.iloc[row].get("Zona", "")),
                "street": _display(data.iloc[row].get("Via", "")),
                "anomalies": sorted(set(anomalies_by_row.get(row, []))),
                "anomaly_dispositions": sorted(
                    set(dispositions_by_row.get(row, []))
                ),
                "neighbor_coherence": round(own_support / total_support, 5) if total_support else 1.0,
                "principal_neighbors": principal_neighbors,
                "movement_history": [
                    dict(item) for item in (movement_details or {}).get(row, ())
                ],
                "special": current in special_groups,
            }
        )
    return points


def export_topology_map(
    data: pd.DataFrame,
    assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    report: TopologyReport,
    output_path: Path,
    *,
    cells: Sequence[Mapping[str, Any]] | None = None,
    route_orders: Mapping[int, Sequence[int]] | None = None,
    previous_assignment: Sequence[int] | np.ndarray | None = None,
    previous_cells: Sequence[Mapping[str, Any]] | None = None,
    movement_details: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
    anomaly_assessments: Mapping[int, Mapping[str, Any]] | None = None,
    special_groups: Iterable[int] = (),
    title: str = "Diagnostica topologica territoriale",
) -> None:
    """Esporta aree, civici, percorsi e anomalie come layer indipendenti.

    ``cells`` contiene le celle di prossimità/Voronoi già ritagliate dal motore
    V13. Queste celle rappresentano soltanto il mosaico dei civici, non un
    confine amministrativo.
    """

    required = {"lat", "lon"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Colonne geografiche mancanti: {sorted(missing)}")
    values = np.asarray(assignment, dtype=np.int64)
    if values.shape != (len(data),):
        raise ValueError("assignment non allineato ai dati")
    previous = None if previous_assignment is None else np.asarray(previous_assignment, dtype=np.int64)
    if previous is not None and previous.shape != values.shape:
        raise ValueError("previous_assignment non allineato ai dati")

    special = {int(group) for group in special_groups}
    points = _point_payload(
        data,
        values,
        graph,
        report,
        previous,
        movement_details,
        anomaly_assessments,
        special,
    )
    areas = []
    for raw_cell in cells or []:
        territory_number = int(raw_cell["territory"])
        areas.append(
            {
                "territory": territory_number,
                "row": int(raw_cell.get("row", -1)),
                "color": str(raw_cell.get("color", PALETTE[(territory_number - 1) % len(PALETTE)])),
                "polygon": raw_cell["polygon"],
            }
        )
    previous_areas = []
    for raw_cell in previous_cells or []:
        territory_number = int(raw_cell["territory"])
        previous_areas.append(
            {
                "territory": territory_number,
                "row": int(raw_cell.get("row", -1)),
                "color": str(
                    raw_cell.get(
                        "color",
                        PALETTE[(territory_number - 1) % len(PALETTE)],
                    )
                ),
                "polygon": raw_cell["polygon"],
            }
        )
    cuts = [
        {
            "left": edge.left,
            "right": edge.right,
            "left_territory": int(values[edge.left]) + 1,
            "right_territory": int(values[edge.right]) + 1,
            "weight": round(edge.weight, 5),
            "coordinates": [
                [float(data.iloc[edge.left]["lat"]), float(data.iloc[edge.left]["lon"])],
                [float(data.iloc[edge.right]["lat"]), float(data.iloc[edge.right]["lon"])],
            ],
        }
        for edge in graph.edges
        if int(values[edge.left]) != int(values[edge.right])
    ]
    routes = []
    for group, rows in sorted((route_orders or {}).items()):
        route_points = [
            [float(data.iloc[int(row)]["lat"]), float(data.iloc[int(row)]["lon"])]
            for row in rows
        ]
        if route_points:
            routes.append({"territory": int(group) + 1, "coordinates": route_points})
    anomalies = []
    for index, anomaly in enumerate(report.anomalies):
        assessment = dict((anomaly_assessments or {}).get(index, {}))
        anomaly_points = [
            [float(data.iloc[row]["lat"]), float(data.iloc[row]["lon"])]
            for row in anomaly.row_ids
        ]
        anomalies.append(
            {
                "index": index,
                "kind": anomaly.kind,
                "severity": round(float(anomaly.severity), 5),
                "territories": [group + 1 for group in anomaly.territories],
                "rows": list(anomaly.row_ids),
                "street": anomaly.street,
                "message": anomaly.message,
                "details": dict(anomaly.details),
                "status": str(assessment.get("status", "actionable")),
                "rule_id": str(assessment.get("rule_id", "")),
                "classification_reason": str(assessment.get("reason", "")),
                "evidence": list(assessment.get("evidence", [])),
                "points": anomaly_points,
            }
        )
    windows = [
        {
            **window.to_dict(),
            "territories": [group + 1 for group in window.territories],
        }
        for window in report.problem_windows
    ]
    territory_totals = {
        str(group + 1): metric.families for group, metric in report.territories.items()
    }
    payload = {
        "points": points,
        "areas": areas,
        "previousAreas": previous_areas,
        "cuts": cuts,
        "routes": routes,
        "anomalies": anomalies,
        "windows": windows,
        "territoryTotals": territory_totals,
        "errorVector": report.error_vector.to_dict(),
        "globalMetrics": report.global_metrics,
        "method": report.method,
        "palette": list(PALETTE),
        "specialGroups": [group + 1 for group in sorted(special)],
        "qualityAssessment": (
            None
            if not anomaly_assessments
            else {
                "actionable": sum(
                    int(item.get("units", 0))
                    for item in anomaly_assessments.values()
                    if item.get("status") == "actionable"
                ),
                "accepted_exception": sum(
                    int(item.get("units", 0))
                    for item in anomaly_assessments.values()
                    if item.get("status") == "accepted_exception"
                ),
                "data_quality_blocked": sum(
                    int(item.get("units", 0))
                    for item in anomaly_assessments.values()
                    if item.get("status") == "data_quality_blocked"
                ),
            }
        ),
    }
    center_lat = float(data["lat"].mean())
    center_lon = float(data["lon"].mean())
    document = f"""<!doctype html>
<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
html,body,#map{{height:100%;margin:0;font-family:system-ui,sans-serif}}#panel{{position:absolute;z-index:1000;top:10px;right:10px;width:min(440px,calc(100vw - 32px));max-height:calc(100vh - 20px);overflow:auto;background:#fff;padding:13px;border-radius:10px;box-shadow:0 2px 16px #0004}}#panel h1{{font-size:17px;margin:0 0 7px}}#panel h2{{font-size:14px;margin:12px 0 5px}}.muted{{font-size:12px;color:#555}}.bad{{color:#a40000;font-weight:700}}select{{max-width:100%;padding:4px}}pre{{font-size:11px;white-space:pre-wrap;background:#f4f4f4;padding:7px;border-radius:6px}}.legend-dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}}@media(max-width:700px){{#panel{{top:auto;bottom:8px;max-height:43vh}}}}
</style></head><body><div id="map"></div><aside id="panel"><h1>{title}</h1>
<div class="muted">Le aree sono celle di prossimità/Voronoi ritagliate: descrivono il mosaico dei civici e non inventano confini amministrativi. I percorsi sono un layer distinto e inizialmente spento.</div>
<h2>Filtro territorio</h2><select id="territory-filter"><option value="all">Tutti i territori</option></select>
<h2>Finestra di problema</h2><select id="window-filter"><option value="all">Tutte</option></select>
<div id="summary"></div><div id="details" class="muted">Seleziona un civico, un'anomalia o una finestra.</div></aside>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>
const payload={_json_for_script(payload)};
const map=L.map('map').setView([{center_lat},{center_lon}],12);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'© OpenStreetMap'}}).addTo(map);
const previousAreaLayer=L.layerGroup(),areaLayer=L.layerGroup().addTo(map),pointLayer=L.layerGroup().addTo(map),specialLayer=L.layerGroup().addTo(map),movedLayer=L.layerGroup().addTo(map),routeLayer=L.layerGroup(),cutLayer=L.layerGroup(),windowLayer=L.layerGroup();
const anomalyLayers={{}};const registry=[];const bounds=[];const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const color=t=>payload.palette[(t-1)%payload.palette.length];
function register(layer,host,territories,normalStyle,hiddenStyle){{registry.push({{layer,host,territories:new Set(territories),normalStyle,hiddenStyle}});}}
for(const cell of payload.areas){{const layer=L.polygon(cell.polygon,{{color:'#fff',weight:.45,fillColor:cell.color,fillOpacity:.28}}).addTo(areaLayer);layer.bindTooltip(`Territorio ${{cell.territory}}`);register(layer,areaLayer,[cell.territory],{{opacity:1,fillOpacity:.28}},{{opacity:0,fillOpacity:0}});}}
for(const cell of payload.previousAreas){{const layer=L.polygon(cell.polygon,{{color:cell.color,weight:1.2,dashArray:'4 4',fillColor:cell.color,fillOpacity:.08}}).addTo(previousAreaLayer);layer.bindTooltip(`Versione grezza · T${{cell.territory}}`);register(layer,previousAreaLayer,[cell.territory],{{opacity:.85,fillOpacity:.08}},{{opacity:0,fillOpacity:0}});}}
for(const point of payload.points){{bounds.push([point.lat,point.lon]);const host=point.special?specialLayer:pointLayer;const layer=L.circleMarker([point.lat,point.lon],{{radius:point.special?7:5,color:point.special?'#111':'#222',weight:point.special?2:1,fillColor:color(point.territory),fillOpacity:.92}}).addTo(host);const changed=point.previous_territory!==point.territory;const kinds=point.anomalies.length?`<br><span class="bad">${{point.anomalies.map(esc).join(', ')}}</span>`:'';const neighbors=point.principal_neighbors.map(n=>`T${{n.territory}}: ${{n.support}}`).join(' · ');const history=point.movement_history.map(item=>`<hr><b>${{esc(item.kind)}}</b><br>${{esc(item.reason)}}<br><small>${{esc(JSON.stringify(item.before_vector))}} → ${{esc(JSON.stringify(item.after_vector))}}</small>`).join('');layer.bindPopup(`<b>${{esc(point.address)}}</b><br>${{point.families}} famiglie · T${{point.territory}}${{changed?` (prima T${{point.previous_territory}})`:''}}${{point.special?' · SPECIALE':''}}<br>${{esc(point.zone)}}${{kinds}}<hr>Coerenza vicini: ${{point.neighbor_coherence}}<br><small>${{neighbors}}</small>${{history}}`);register(layer,host,[point.territory],{{opacity:1,fillOpacity:.92}},{{opacity:0,fillOpacity:0}});if(changed){{const moved=L.circleMarker([point.lat,point.lon],{{radius:10,color:'#00a6fb',weight:3,fill:false}}).addTo(movedLayer);moved.bindTooltip(`Spostato: T${{point.previous_territory}} → T${{point.territory}}`);register(moved,movedLayer,[point.territory,point.previous_territory],{{opacity:1,fillOpacity:0}},{{opacity:0,fillOpacity:0}});}}}}
for(const route of payload.routes){{const layer=L.polyline(route.coordinates,{{color:color(route.territory),weight:4,opacity:.82}}).addTo(routeLayer);layer.bindTooltip(`Percorso suggerito T${{route.territory}}`);register(layer,routeLayer,[route.territory],{{opacity:.82}},{{opacity:0}});}}
for(const cut of payload.cuts){{const layer=L.polyline(cut.coordinates,{{color:'#555',weight:1,opacity:.32,dashArray:'2 4'}}).addTo(cutLayer);layer.bindTooltip(`Taglio percettivo T${{cut.left_territory}}/T${{cut.right_territory}} · peso ${{cut.weight}}`);register(layer,cutLayer,[cut.left_territory,cut.right_territory],{{opacity:.32}},{{opacity:0}});}}
const anomalyColors={{disconnected_component:'#b00020',severe_island:'#e65100',peninsula:'#7b1fa2',hole:'#0057b8',street_alternation:'#111',street_fragmentation:'#6d4c41',locked_block_split:'#c00080',barrier_crossing:'#00695c'}};
for(const anomaly of payload.anomalies){{const layerKey=`${{anomaly.status}} · ${{anomaly.kind}}`;if(!anomalyLayers[layerKey])anomalyLayers[layerKey]=L.layerGroup().addTo(map);const host=anomalyLayers[layerKey];const c=anomalyColors[anomaly.kind]||'#b00020';const reason=anomaly.classification_reason?`<hr><b>${{esc(anomaly.status)}}</b><br>${{esc(anomaly.classification_reason)}}`:'';for(const ll of anomaly.points){{const layer=L.circleMarker(ll,{{radius:11,color:c,weight:3,fill:false,dashArray:anomaly.status==='actionable'?'4 3':'1 5'}}).addTo(host);layer.bindPopup(`<b>${{esc(anomaly.kind)}}</b><br>${{esc(anomaly.message)}}<br>Territori: ${{anomaly.territories.join(', ')}} · gravità ${{anomaly.severity}}${{reason}}`);register(layer,host,anomaly.territories,{{opacity:1,fillOpacity:0}},{{opacity:0,fillOpacity:0}});}}}}
const overlays={{'Aree territoriali · versione grezza':previousAreaLayer,'Aree territoriali · versione rifinita':areaLayer,'Civici ordinari':pointLayer,'Territori speciali':specialLayer,'Civici spostati':movedLayer,'Percorsi suggeriti':routeLayer,'Tagli fra vicini':cutLayer,'Finestre di problema':windowLayer}};for(const [kind,layer] of Object.entries(anomalyLayers))overlays[`Anomalie · ${{kind}}`]=layer;L.control.layers(null,overlays,{{collapsed:false}}).addTo(map);
const territorySelect=document.getElementById('territory-filter');for(const territory of Object.keys(payload.territoryTotals).map(Number).sort((a,b)=>a-b)){{const option=document.createElement('option');option.value=territory;option.textContent=`Territorio ${{territory}} · ${{payload.territoryTotals[territory]}} famiglie`;territorySelect.appendChild(option);}}
function applyTerritoryFilter(){{const raw=territorySelect.value;for(const item of registry){{const visible=raw==='all'||item.territories.has(Number(raw));if(item.layer.setStyle)item.layer.setStyle(visible?item.normalStyle:item.hiddenStyle);}}}}
territorySelect.addEventListener('change',applyTerritoryFilter);
const windowSelect=document.getElementById('window-filter');for(const windowData of payload.windows){{const option=document.createElement('option');option.value=windowData.rank;option.textContent=`${{windowData.rank}}. T${{windowData.territories.join('/')}} · ${{windowData.anomaly_kinds.join(', ')}}`;windowSelect.appendChild(option);}}
windowSelect.addEventListener('change',()=>{{windowLayer.clearLayers();if(windowSelect.value==='all')return;const w=payload.windows.find(item=>String(item.rank)===windowSelect.value);const pts=w.row_ids.map(row=>payload.points[row]).filter(Boolean).map(p=>[p.lat,p.lon]);if(pts.length){{const hull=L.polygon(pts,{{color:'#ff006e',weight:3,fillOpacity:.08}}).addTo(windowLayer);map.fitBounds(hull.getBounds(),{{padding:[35,35]}});}}document.getElementById('details').innerHTML=`<h2>Finestra ${{w.rank}}</h2>Territori ${{w.territories.join(', ')}}<br>${{w.anomaly_kinds.map(esc).join('<br>')}}`;}});
const quality=payload.qualityAssessment?`<h2>Classificazione residui</h2><pre>${{esc(JSON.stringify(payload.qualityAssessment,null,2))}}</pre>`:'';document.getElementById('summary').innerHTML=`<h2>Vettore lessicografico</h2><pre>${{esc(JSON.stringify(payload.errorVector,null,2))}}</pre><span class="bad">${{payload.globalMetrics.disconnected_territories}} territori ordinari disconnessi</span> · ${{payload.anomalies.length}} anomalie${{quality}}`;
if(bounds.length)map.fitBounds(bounds,{{padding:[18,18]}});
</script></body></html>"""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
