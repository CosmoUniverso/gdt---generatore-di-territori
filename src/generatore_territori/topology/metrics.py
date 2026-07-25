"""Misure topologiche deterministiche per assegnazioni territoriali.

Il modulo mantiene separate le classi di errore.  ``TopologyErrorVector`` è
ordinato lessicograficamente: una riduzione delle componenti disconnesse viene
quindi valutata prima di qualunque vantaggio numerico sul numero di famiglie.

Le relazioni qui misurate sono percettive, non confini amministrativi. Il
grafo usa vicinanza geometrica e continuità della stessa via; le distanze
pedonali, quando disponibili, sono una metrica distinta e subordinata.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np


def _normalise(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _civic_number(value: object) -> int:
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else 10**9


def _civic_key(value: object) -> str:
    return _normalise(value).replace(" ", "")


@dataclass(frozen=True)
class Neighbor:
    row: int
    distance_m: float
    weight: float


@dataclass(frozen=True)
class TopologyEdge:
    left: int
    right: int
    distance_m: float
    weight: float


@dataclass
class TopologyGraph:
    """Grafo percettivo e ordinamenti delle vie usati dal critico."""

    xy: np.ndarray
    streets: np.ndarray
    civic_numbers: np.ndarray
    civic_keys: np.ndarray
    neighbors: list[list[Neighbor]]
    edges: list[TopologyEdge]
    street_orders: dict[str, list[int]]
    street_segments: dict[str, list[list[int]]]
    component_radius_m: float = 420.0
    same_street_component_radius_m: float = 900.0
    street_segment_gap_m: float = 300.0
    method: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, order=True)
class TopologyErrorVector:
    """Vettore d'errore in ordine di priorità assoluta."""

    disconnected_components: int
    severe_islands: int
    peninsulas_and_holes: int
    topological_interlocks: int
    street_fragmentations: int
    nucleus_barrier_violations: int
    boundary_complexity: int
    walking_dispersion: float
    family_balance_mse: float

    def as_tuple(self) -> tuple[int | float, ...]:
        return tuple(asdict(self).values())

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class TopologyAnomaly:
    kind: str
    severity: float
    territories: tuple[int, ...]
    row_ids: tuple[int, ...] = ()
    street: str = ""
    message: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": round(float(self.severity), 6),
            "territories": list(self.territories),
            "row_ids": list(self.row_ids),
            "street": self.street,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class TerritoryTopology:
    territory: int
    rows: tuple[int, ...]
    families: int
    components: tuple[tuple[int, ...], ...]
    component_families: tuple[int, ...]
    special: bool
    mean_neighbor_coherence: float
    minimum_neighbor_coherence: float
    walking_diameter_m: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rows"] = list(self.rows)
        payload["components"] = [list(component) for component in self.components]
        payload["component_families"] = list(self.component_families)
        return payload


@dataclass(frozen=True)
class StreetTopology:
    street: str
    rows: tuple[int, ...]
    run_territories: tuple[int, ...]
    segment_run_territories: tuple[tuple[int, ...], ...]
    transitions: int
    fragmentations: int
    alternating_windows: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rows"] = list(self.rows)
        payload["run_territories"] = list(self.run_territories)
        payload["segment_run_territories"] = [
            list(segment) for segment in self.segment_run_territories
        ]
        return payload


@dataclass(frozen=True)
class ProblemWindow:
    rank: int
    territories: tuple[int, ...]
    anomaly_indices: tuple[int, ...]
    anomaly_kinds: tuple[str, ...]
    row_ids: tuple[int, ...]
    priority: tuple[int, float, int]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["territories"] = list(self.territories)
        payload["anomaly_indices"] = list(self.anomaly_indices)
        payload["anomaly_kinds"] = list(self.anomaly_kinds)
        payload["row_ids"] = list(self.row_ids)
        payload["priority"] = list(self.priority)
        return payload


@dataclass
class TopologyReport:
    error_vector: TopologyErrorVector
    anomalies: list[TopologyAnomaly]
    territories: dict[int, TerritoryTopology]
    streets: dict[str, StreetTopology]
    problem_windows: list[ProblemWindow]
    global_metrics: dict[str, Any]
    method: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_vector": self.error_vector.to_dict(),
            "global_metrics": self.global_metrics,
            "method": self.method,
            "territories": {
                str(group): metrics.to_dict()
                for group, metrics in sorted(self.territories.items())
            },
            "streets": {
                street: metrics.to_dict()
                for street, metrics in sorted(self.streets.items())
            },
            "anomalies": [anomaly.to_dict() for anomaly in self.anomalies],
            "problem_windows": [window.to_dict() for window in self.problem_windows],
        }


@dataclass(frozen=True)
class CandidateDecision:
    accepted: bool
    reasons: tuple[str, ...]
    before: TopologyErrorVector
    after: TopologyErrorVector
    first_changed_metric: str | None


class TopologyValidationError(RuntimeError):
    """Errore rigido: l'assegnazione non è approvabile topologicamente."""


def build_topology_graph(
    xy: np.ndarray,
    streets: Sequence[object],
    civics: Sequence[object] | None = None,
    *,
    neighbor_count: int = 12,
    max_neighbor_distance_m: float = 650.0,
    component_radius_m: float = 420.0,
    same_street_component_radius_m: float = 900.0,
    street_segment_gap_m: float = 300.0,
) -> TopologyGraph:
    """Costruisce un grafo deterministico di vicinanza percettiva.

    Gli archi k-NN servono a misurare supporto locale e confini. La
    connettività territoriale usa invece le due soglie dichiarate nel report,
    così il risultato non dipende dal numero scelto di vicini.
    """

    points = np.asarray(xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("xy deve avere forma (n, 2)")
    if not np.isfinite(points).all():
        raise ValueError("xy contiene coordinate non finite")
    n = len(points)
    if len(streets) != n:
        raise ValueError("streets e xy devono avere la stessa lunghezza")
    if civics is not None and len(civics) != n:
        raise ValueError("civics e xy devono avere la stessa lunghezza")
    street_values = np.asarray([_normalise(value) for value in streets], dtype=object)
    civic_values = list(civics) if civics is not None else [""] * n
    civic_numbers = np.asarray(
        [_civic_number(value) if civics is not None else 10**9 for value in civic_values],
        dtype=np.int64,
    )
    civic_keys = np.asarray(
        [_civic_key(value) if civics is not None else "" for value in civic_values],
        dtype=object,
    )

    if n == 0:
        return TopologyGraph(
            points,
            street_values,
            civic_numbers,
            civic_keys,
            [],
            [],
            {},
            {},
            component_radius_m,
            same_street_component_radius_m,
            street_segment_gap_m,
            {
                "neighbor_count": neighbor_count,
                "max_neighbor_distance_m": max_neighbor_distance_m,
                "component_radius_m": component_radius_m,
                "same_street_component_radius_m": same_street_component_radius_m,
                "street_segment_gap_m": street_segment_gap_m,
            },
        )

    delta = points[:, None, :] - points[None, :, :]
    distance_matrix = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distance_matrix, math.inf)
    edge_map: dict[tuple[int, int], TopologyEdge] = {}
    coincident_duplicate_pairs = 0
    k = min(max(0, int(neighbor_count)), max(0, n - 1))
    for row in range(n):
        ordered = np.argsort(distance_matrix[row], kind="stable")[:k]
        for raw_other in ordered:
            other = int(raw_other)
            distance = float(distance_matrix[row, other])
            if distance > max_neighbor_distance_m:
                continue
            same_street = bool(street_values[row]) and street_values[row] == street_values[other]
            if (
                same_street
                and civic_keys[row]
                and civic_keys[row] == civic_keys[other]
                and distance < 1.0
            ):
                coincident_duplicate_pairs += int(row < other)
                continue
            weight = math.exp(-distance / 180.0)
            if same_street:
                weight *= 3.5
            if distance < 80.0:
                weight *= 1.6
            left, right = sorted((row, other))
            previous = edge_map.get((left, right))
            edge = TopologyEdge(left, right, distance, weight)
            if previous is None or edge.weight > previous.weight:
                edge_map[(left, right)] = edge

    grouped: dict[str, list[int]] = defaultdict(list)
    for row, street in enumerate(street_values):
        if street:
            grouped[str(street)].append(row)
    street_orders: dict[str, list[int]] = {}
    street_segments: dict[str, list[list[int]]] = {}
    for street, ids in sorted(grouped.items()):
        if len(ids) == 1:
            street_orders[street] = ids
            street_segments[street] = [ids]
            continue
        numeric_ids = [row for row in ids if civic_numbers[row] < 10**9]
        segments: list[list[int]] = []
        if len(numeric_ids) >= max(4, int(math.ceil(len(ids) * 0.70))):
            for parity in (1, 0):
                segment = sorted(
                    (row for row in numeric_ids if int(civic_numbers[row]) % 2 == parity),
                    key=lambda row: (int(civic_numbers[row]), str(civic_keys[row]), row),
                )
                if segment:
                    segments.append(segment)
            unknown = sorted(row for row in ids if civic_numbers[row] >= 10**9)
            if unknown:
                segments.append(unknown)
            ordered_ids = sorted(
                ids,
                key=lambda row: (int(civic_numbers[row]), str(civic_keys[row]), row),
            )
        else:
            local = points[ids]
            centered = local - local.mean(axis=0)
            try:
                _, _, vectors = np.linalg.svd(centered, full_matrices=False)
                projection = centered @ vectors[0]
            except np.linalg.LinAlgError:
                projection = np.arange(len(ids), dtype=float)
            ordering = sorted(
                range(len(ids)),
                key=lambda position: (
                    float(projection[position]),
                    int(civic_numbers[ids[position]]),
                    ids[position],
                ),
            )
            ordered_ids = [ids[position] for position in ordering]
            segments = [ordered_ids]
        split_segments: list[list[int]] = []
        for segment in segments:
            current: list[int] = []
            for row in segment:
                if current:
                    distance = float(np.linalg.norm(points[current[-1]] - points[row]))
                    if distance > street_segment_gap_m:
                        split_segments.append(current)
                        current = []
                current.append(row)
            if current:
                split_segments.append(current)
        street_orders[street] = ordered_ids
        street_segments[street] = split_segments
        # I civici consecutivi della stessa via devono contribuire al supporto
        # anche quando un centro urbano molto denso li esclude dai primi k-NN.
        for segment in segments:
            for left, right in zip(segment, segment[1:]):
                distance = float(np.linalg.norm(points[left] - points[right]))
                if distance > same_street_component_radius_m:
                    continue
                if (
                    civic_keys[left]
                    and civic_keys[left] == civic_keys[right]
                    and distance < 1.0
                ):
                    continue
                a, b = sorted((left, right))
                weight = math.exp(-distance / 180.0) * 3.5
                if distance < 80.0:
                    weight *= 1.6
                previous = edge_map.get((a, b))
                edge = TopologyEdge(a, b, distance, weight)
                if previous is None or edge.weight > previous.weight:
                    edge_map[(a, b)] = edge

    edges = [edge_map[key] for key in sorted(edge_map)]
    neighbors: list[list[Neighbor]] = [[] for _ in range(n)]
    for edge in edges:
        neighbors[edge.left].append(Neighbor(edge.right, edge.distance_m, edge.weight))
        neighbors[edge.right].append(Neighbor(edge.left, edge.distance_m, edge.weight))
    for items in neighbors:
        items.sort(key=lambda item: (item.distance_m, item.row))
    return TopologyGraph(
        points,
        street_values,
        civic_numbers,
        civic_keys,
        neighbors,
        edges,
        street_orders,
        street_segments,
        component_radius_m,
        same_street_component_radius_m,
        street_segment_gap_m,
        {
            "neighbor_count": k,
            "max_neighbor_distance_m": float(max_neighbor_distance_m),
            "component_radius_m": float(component_radius_m),
            "same_street_component_radius_m": float(same_street_component_radius_m),
            "street_segment_gap_m": float(street_segment_gap_m),
            "street_order": "numerazione e parità; asse principale PCA come fallback",
            "street_continuity": (
                "numerazione separata pari/dispari quando almeno il 70% dei civici "
                "è numerico; nuova tratta oltre il salto geometrico configurato"
            ),
            "coincident_duplicate_edges_ignored": coincident_duplicate_pairs,
            "representation": "grafo percettivo, non confine amministrativo",
        },
    )


def territory_components(ids: Sequence[int], graph: TopologyGraph) -> list[list[int]]:
    """Restituisce componenti geografiche deterministiche del sottoinsieme."""

    rows = sorted({int(value) for value in ids})
    if not rows:
        return []
    local_graph = nx.Graph()
    local_graph.add_nodes_from(rows)
    for position, left in enumerate(rows):
        for right in rows[position + 1 :]:
            distance = float(np.linalg.norm(graph.xy[left] - graph.xy[right]))
            same_street = bool(graph.streets[left]) and graph.streets[left] == graph.streets[right]
            if distance <= graph.component_radius_m or (
                same_street and distance <= graph.same_street_component_radius_m
            ):
                local_graph.add_edge(left, right)
    components = [sorted(component) for component in nx.connected_components(local_graph)]
    components.sort(key=lambda component: (component[0], len(component)))
    return components


def _support_by_territory(
    row_ids: Iterable[int],
    assignment: np.ndarray,
    graph: TopologyGraph,
    *,
    external_only: bool = False,
) -> dict[int, float]:
    rows = set(int(row) for row in row_ids)
    support: dict[int, float] = defaultdict(float)
    for row in sorted(rows):
        own = int(assignment[row])
        for neighbor in graph.neighbors[row]:
            if neighbor.row in rows:
                continue
            group = int(assignment[neighbor.row])
            if external_only and group == own:
                continue
            support[group] += neighbor.weight
    return dict(support)


def _territories_for_rows(
    rows: Sequence[int],
    own_group: int,
    assignment: np.ndarray,
    graph: TopologyGraph,
    limit: int = 3,
) -> tuple[int, ...]:
    support = _support_by_territory(rows, assignment, graph, external_only=True)
    external = [
        group
        for group, _ in sorted(support.items(), key=lambda item: (-item[1], item[0]))
        if group != own_group
    ][:limit]
    return tuple([own_group, *external])


def _neighbor_coherence(row: int, assignment: np.ndarray, graph: TopologyGraph) -> float:
    support: dict[int, float] = defaultdict(float)
    for neighbor in graph.neighbors[row]:
        support[int(assignment[neighbor.row])] += neighbor.weight
    total = sum(support.values())
    return support.get(int(assignment[row]), 0.0) / total if total > 0 else 1.0


def _induced_connectivity_graph(rows: Sequence[int], graph: TopologyGraph) -> nx.Graph:
    output = nx.Graph()
    output.add_nodes_from(rows)
    for position, left in enumerate(rows):
        for right in rows[position + 1 :]:
            distance = float(np.linalg.norm(graph.xy[left] - graph.xy[right]))
            same_street = bool(graph.streets[left]) and graph.streets[left] == graph.streets[right]
            if distance <= graph.component_radius_m or (
                same_street and distance <= graph.same_street_component_radius_m
            ):
                output.add_edge(left, right, distance_m=distance)
    return output


def _peninsula_anomalies(
    group: int,
    rows: Sequence[int],
    assignment: np.ndarray,
    graph: TopologyGraph,
) -> list[TopologyAnomaly]:
    if len(rows) < 4:
        return []
    induced = _induced_connectivity_graph(rows, graph)
    if not nx.is_connected(induced):
        # Non nascondere difetti subordinati finché esiste un errore più grave.
        # Ogni componente viene criticata autonomamente: in questo modo la
        # rimozione di un satellite non fa "comparire" una penisola preesistente
        # e non produce una falsa regressione nel vettore lessicografico.
        output: list[TopologyAnomaly] = []
        components = [sorted(component) for component in nx.connected_components(induced)]
        components.sort(key=lambda component: (component[0], len(component)))
        for component in components:
            output.extend(
                _peninsula_anomalies(group, component, assignment, graph)
            )
        return output
    candidates: dict[tuple[int, ...], TopologyAnomaly] = {}
    max_appendage = max(2, int(math.ceil(len(rows) * 0.25)))
    for left, right in sorted(nx.bridges(induced)):
        trial = induced.copy()
        trial.remove_edge(left, right)
        sides = [sorted(component) for component in nx.connected_components(trial)]
        appendage = min(sides, key=lambda side: (len(side), side))
        if len(appendage) > max_appendage:
            continue
        support = _support_by_territory(appendage, assignment, graph, external_only=True)
        external = [(target, value) for target, value in support.items() if target != group]
        external.sort(key=lambda item: (-item[1], item[0]))
        external_edges = sum(
            1
            for row in appendage
            for neighbor in graph.neighbors[row]
            if int(assignment[neighbor.row]) != group
        )
        if external_edges < 2 or not external:
            continue
        bridge_distance = float(induced.edges[left, right].get("distance_m", 0.0))
        severity = sum(value for _, value in external) / max(1.0, len(appendage))
        key = tuple(appendage)
        candidates[key] = TopologyAnomaly(
            kind="peninsula",
            severity=severity,
            territories=tuple([group, *[target for target, _ in external[:3]]]),
            row_ids=key,
            message="Appendice collegata al nucleo da un solo ponte interno",
            details={
                "bridge": [left, right],
                "bridge_distance_m": round(bridge_distance, 3),
                "external_edges": external_edges,
            },
        )
    # Se due ponti descrivono appendici annidate, conserva quella più piccola.
    ordered = sorted(candidates.values(), key=lambda item: (len(item.row_ids), item.row_ids))
    selected: list[TopologyAnomaly] = []
    for candidate in ordered:
        rows_set = set(candidate.row_ids)
        if any(rows_set >= set(existing.row_ids) for existing in selected):
            continue
        selected.append(candidate)
    return selected


def _is_surrounded(
    row: int,
    target_neighbors: Sequence[int],
    graph: TopologyGraph,
    maximum_gap_degrees: float = 210.0,
) -> bool:
    angles = []
    for other in target_neighbors:
        delta = graph.xy[other] - graph.xy[row]
        if float(np.linalg.norm(delta)) < 1e-9:
            continue
        angles.append(math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 360.0)
    if len(angles) < 3:
        return False
    angles.sort()
    gaps = [right - left for left, right in zip(angles, angles[1:])]
    gaps.append(angles[0] + 360.0 - angles[-1])
    return max(gaps) <= maximum_gap_degrees


def _hole_anomalies(assignment: np.ndarray, graph: TopologyGraph) -> list[TopologyAnomaly]:
    anomalies: list[TopologyAnomaly] = []
    for row in range(len(assignment)):
        support: dict[int, float] = defaultdict(float)
        neighbor_rows: dict[int, list[int]] = defaultdict(list)
        for neighbor in graph.neighbors[row]:
            group = int(assignment[neighbor.row])
            support[group] += neighbor.weight
            neighbor_rows[group].append(neighbor.row)
        if not support:
            continue
        own_group = int(assignment[row])
        total = sum(support.values())
        target, target_support = max(support.items(), key=lambda item: (item[1], -item[0]))
        if target == own_group or len(set(neighbor_rows[target])) < 3:
            continue
        if target_support / total < 0.65:
            continue
        if not _is_surrounded(row, sorted(set(neighbor_rows[target])), graph):
            continue
        anomalies.append(
            TopologyAnomaly(
                kind="hole",
                severity=target_support / total,
                territories=(target, own_group),
                row_ids=(row,),
                message="Civico di un altro territorio circondato dal territorio indicato",
                details={"surrounding_territory": target, "assigned_territory": own_group},
            )
        )
    return anomalies


def _street_metrics(
    assignment: np.ndarray,
    graph: TopologyGraph,
    weights: np.ndarray,
) -> tuple[dict[str, StreetTopology], list[TopologyAnomaly], int, int, int, int]:
    metrics: dict[str, StreetTopology] = {}
    anomalies: list[TopologyAnomaly] = []
    total_fragmentations = 0
    total_alternations = 0
    total_transitions = 0
    coincident_assignment_splits = 0
    for street, rows in sorted(graph.street_orders.items()):
        if len(rows) < 2:
            continue
        segment_runs: list[tuple[int, ...]] = []
        segment_fragmentations: list[int] = []
        segment_alternations: list[int] = []
        segment_transitions: list[int] = []
        for segment in graph.street_segments.get(street, [rows]):
            tokens: list[int] = []
            position = 0
            while position < len(segment):
                row = segment[position]
                key = str(graph.civic_keys[row])
                token_rows = [row]
                position += 1
                while (
                    key
                    and position < len(segment)
                    and str(graph.civic_keys[segment[position]]) == key
                ):
                    token_rows.append(segment[position])
                    position += 1
                family_support: dict[int, int] = defaultdict(int)
                for token_row in token_rows:
                    family_support[int(assignment[token_row])] += int(weights[token_row])
                if len(family_support) > 1:
                    coincident_assignment_splits += 1
                    # Una stessa identità civica presente in più zone è un dato
                    # intenzionalmente ambiguo: resta nell'audit ma non può
                    # creare da sola una falsa sequenza A-B-A. Il rifinitore non
                    # deve usare il peso maggiore per fondere implicitamente le
                    # righe cross-zone.
                    continue
                chosen = min(
                    family_support,
                    key=lambda group: (-family_support[group], group),
                )
                tokens.append(chosen)
            if not tokens:
                continue
            runs = [tokens[0]]
            for group in tokens[1:]:
                if group != runs[-1]:
                    runs.append(group)
            counts: dict[int, int] = defaultdict(int)
            for group in runs:
                counts[group] += 1
            segment_runs.append(tuple(runs))
            segment_fragmentations.append(
                sum(count - 1 for count in counts.values() if count > 1)
            )
            segment_alternations.append(
                sum(
                    1
                    for index in range(max(0, len(runs) - 3))
                    if runs[index] == runs[index + 2]
                    and runs[index + 1] == runs[index + 3]
                    and runs[index] != runs[index + 1]
                )
            )
            segment_transitions.append(max(0, len(runs) - 1))
        if not segment_runs:
            continue
        fragmentations = max(segment_fragmentations)
        alternations = max(segment_alternations)
        transitions = max(segment_transitions)
        worst_index = max(
            range(len(segment_runs)),
            key=lambda index: (
                segment_alternations[index],
                segment_fragmentations[index],
                len(segment_runs[index]),
                tuple(-group for group in segment_runs[index]),
            ),
        )
        runs = segment_runs[worst_index]
        metric = StreetTopology(
            street=street,
            rows=tuple(rows),
            run_territories=tuple(runs),
            segment_run_territories=tuple(segment_runs),
            transitions=transitions,
            fragmentations=fragmentations,
            alternating_windows=alternations,
        )
        metrics[street] = metric
        total_fragmentations += fragmentations
        total_alternations += alternations
        total_transitions += transitions
        involved = tuple(sorted(set(runs)))
        if fragmentations:
            anomalies.append(
                TopologyAnomaly(
                    kind="street_fragmentation",
                    severity=float(fragmentations),
                    territories=involved,
                    row_ids=tuple(rows),
                    street=street,
                    message="La stessa via rientra più volte nello stesso territorio",
                    details={
                        "runs": list(runs),
                        "segment_runs": [list(segment) for segment in segment_runs],
                        "fragmentations": fragmentations,
                    },
                )
            )
        if alternations:
            anomalies.append(
                TopologyAnomaly(
                    kind="street_alternation",
                    severity=float(alternations),
                    territories=involved,
                    row_ids=tuple(rows),
                    street=street,
                    message="Alternanza A-B-A-B lungo la stessa via",
                    details={
                        "runs": list(runs),
                        "segment_runs": [list(segment) for segment in segment_runs],
                        "alternating_windows": alternations,
                    },
                )
            )
    return (
        metrics,
        anomalies,
        total_fragmentations,
        total_alternations,
        total_transitions,
        coincident_assignment_splits,
    )


def _normalise_locked_blocks(locked_blocks: Iterable[Iterable[int]] | None) -> list[tuple[int, ...]]:
    if locked_blocks is None:
        return []
    return [tuple(sorted({int(row) for row in block})) for block in locked_blocks]


def _normalise_barriers(barrier_pairs: Iterable[tuple[int, int]] | None) -> set[tuple[int, int]]:
    if barrier_pairs is None:
        return set()
    return {tuple(sorted((int(left), int(right)))) for left, right in barrier_pairs}


def analyze_assignment(
    assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    *,
    weights: Sequence[int] | np.ndarray | None = None,
    walking_distances_m: np.ndarray | None = None,
    target_families: int = 150,
    special_groups: Iterable[int] = (),
    locked_blocks: Iterable[Iterable[int]] | None = None,
    barrier_pairs: Iterable[tuple[int, int]] | None = None,
    problem_window_max_groups: int = 6,
) -> TopologyReport:
    """Analizza un'assegnazione senza modificarla."""

    values = np.asarray(assignment, dtype=np.int64)
    if values.ndim != 1 or len(values) != len(graph.xy):
        raise ValueError("assignment deve avere una voce per ogni riga del grafo")
    if np.any(values < 0):
        raise ValueError("assignment contiene territori mancanti")
    family_weights = (
        np.ones(len(values), dtype=np.int64)
        if weights is None
        else np.asarray(weights, dtype=np.int64)
    )
    if family_weights.shape != values.shape or np.any(family_weights < 0):
        raise ValueError("weights deve essere non negativo e allineato all'assegnazione")
    if walking_distances_m is not None:
        walking_distances_m = np.asarray(walking_distances_m, dtype=float)
        if walking_distances_m.shape != (len(values), len(values)):
            raise ValueError("walking_distances_m deve avere forma (n, n)")

    special = {int(group) for group in special_groups}
    members: dict[int, list[int]] = defaultdict(list)
    for row, group in enumerate(values):
        members[int(group)].append(row)

    anomalies: list[TopologyAnomaly] = []
    territory_metrics: dict[int, TerritoryTopology] = {}
    disconnected_count = 0
    severe_island_keys: set[tuple[int, tuple[int, ...]]] = set()
    peninsulas = 0
    walking_dispersion = 0.0
    walking_maximum = 0.0
    family_errors: list[int] = []

    coherence = np.array(
        [_neighbor_coherence(row, values, graph) for row in range(len(values))],
        dtype=float,
    )
    for group, rows in sorted(members.items()):
        components = territory_components(rows, graph)
        components.sort(
            key=lambda component: (
                -int(family_weights[component].sum()),
                -len(component),
                component[0],
            )
        )
        component_families = tuple(int(family_weights[component].sum()) for component in components)
        families = int(family_weights[rows].sum())
        walking_diameter: float | None = None
        if walking_distances_m is not None:
            matrix = walking_distances_m[np.ix_(rows, rows)]
            finite = matrix[np.isfinite(matrix)]
            if finite.size != matrix.size:
                walking_diameter = math.inf
                walking_dispersion += 10_000.0
                walking_maximum = math.inf
            elif finite.size:
                walking_diameter = float(finite.max())
                walking_dispersion += float(np.quantile(finite, 0.9))
                walking_maximum = max(walking_maximum, walking_diameter)
        territory_metrics[group] = TerritoryTopology(
            territory=group,
            rows=tuple(sorted(rows)),
            families=families,
            components=tuple(tuple(component) for component in components),
            component_families=component_families,
            special=group in special,
            mean_neighbor_coherence=round(float(coherence[rows].mean()), 6),
            minimum_neighbor_coherence=round(float(coherence[rows].min()), 6),
            walking_diameter_m=None if walking_diameter is None else round(walking_diameter, 3),
        )
        if group not in special:
            family_errors.append((families - int(target_families)) ** 2)
            if len(components) > 1:
                disconnected_count += len(components) - 1
                for component_index, component in enumerate(components[1:], start=2):
                    territories = _territories_for_rows(component, group, values, graph)
                    component_total = int(family_weights[component].sum())
                    share = component_total / max(families, 1)
                    anomalies.append(
                        TopologyAnomaly(
                            kind="disconnected_component",
                            severity=float(component_total),
                            territories=territories,
                            row_ids=tuple(component),
                            message="Componente priva di collegamento geografico al nucleo del territorio",
                            details={
                                "component_number": component_index,
                                "component_families": component_total,
                                "territory_families": families,
                            },
                        )
                    )
                    if len(component) <= 2 or share <= 0.20:
                        key = (group, tuple(component))
                        severe_island_keys.add(key)
                        anomalies.append(
                            TopologyAnomaly(
                                kind="severe_island",
                                severity=max(1.0, (1.0 - share) * component_total),
                                territories=territories,
                                row_ids=tuple(component),
                                message="Satellite piccolo rispetto al nucleo principale",
                                details={"family_share": round(share, 6)},
                            )
                        )
            group_peninsulas = _peninsula_anomalies(group, rows, values, graph)
            peninsulas += len(group_peninsulas)
            anomalies.extend(group_peninsulas)

    # Isole connesse ma localmente immerse in un territorio diverso. Un
    # territorio costituito da un solo civico che raggiunge già la fascia
    # ideale minima è un nucleo indivisibile (tipicamente un grande
    # condominio), non un satellite da spostare.
    indivisible_singletons = {
        group
        for group, rows in members.items()
        if group not in special
        and len(rows) == 1
        and int(family_weights[rows].sum())
        >= int(math.ceil(float(target_families) * 0.80))
    }
    local_island_candidates: list[dict[str, Any]] = []
    for row in range(len(values)):
        group = int(values[row])
        if group in special or group in indivisible_singletons:
            continue
        support: dict[int, float] = defaultdict(float)
        counts: dict[int, int] = defaultdict(int)
        for neighbor in graph.neighbors[row]:
            target = int(values[neighbor.row])
            support[target] += neighbor.weight
            counts[target] += 1
        if not support:
            continue
        total = sum(support.values())
        own = support.get(group, 0.0)
        target, best = max(support.items(), key=lambda item: (item[1], -item[0]))
        if target == group or counts[target] < 2:
            continue
        if own / total <= 0.25 and best / total >= 0.60:
            key = (group, (row,))
            if key not in severe_island_keys:
                local_island_candidates.append(
                    {
                        "row": row,
                        "group": group,
                        "target": target,
                        "severity": best - own,
                        "own_support_share": own / total,
                        "best_external_share": best / total,
                    }
                )

    candidate_rows_by_group: dict[int, set[int]] = defaultdict(set)
    for candidate in local_island_candidates:
        candidate_rows_by_group[int(candidate["group"])].add(int(candidate["row"]))
    territory_level_low_coherence: list[dict[str, Any]] = []
    territory_level_groups: set[int] = set()
    for group, candidate_rows_set in sorted(candidate_rows_by_group.items()):
        candidate_rows = sorted(candidate_rows_set)
        group_rows = members[group]
        candidate_families = int(family_weights[candidate_rows].sum())
        territory_families = int(family_weights[group_rows].sum())
        family_share = candidate_families / max(territory_families, 1)
        points = graph.xy[group_rows]
        diameter = 0.0
        if len(points) > 1:
            delta = points[:, None, :] - points[None, :, :]
            diameter = float(np.sqrt(np.sum(delta * delta, axis=2)).max())
        if (
            len(candidate_rows) >= 2
            and family_share >= 0.80
            and diameter <= graph.component_radius_m
        ):
            territory_level_groups.add(group)
            territory_level_low_coherence.append(
                {
                    "territory": int(group),
                    "territory_number": int(group) + 1,
                    "rows": candidate_rows,
                    "families": territory_families,
                    "low_coherence_families": candidate_families,
                    "family_share": round(family_share, 6),
                    "diameter_m": round(diameter, 3),
                    "reason": (
                        "i civici a bassa coerenza coprono almeno l'80% delle "
                        "famiglie di un territorio compatto; è un nucleo di bordo, "
                        "non un satellite minoritario"
                    ),
                }
            )

    # Civici consecutivi immersi nello stesso territorio esterno rappresentano
    # un solo blocco anomalo. Contarli riga per riga gonfierebbe il residuo e
    # contraddirebbe la regola operativa di muovere blocchi naturali.
    grouped_islands: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for candidate in local_island_candidates:
        grouped_islands[(candidate["group"], candidate["target"])].append(candidate)
    for (group, target), candidates in sorted(grouped_islands.items()):
        if group in territory_level_groups:
            continue
        candidate_rows = sorted(int(candidate["row"]) for candidate in candidates)
        candidate_by_row = {int(candidate["row"]): candidate for candidate in candidates}
        local_graph = nx.Graph()
        local_graph.add_nodes_from(candidate_rows)
        for position, left in enumerate(candidate_rows):
            for right in candidate_rows[position + 1 :]:
                distance = float(np.linalg.norm(graph.xy[left] - graph.xy[right]))
                same_street = (
                    bool(graph.streets[left])
                    and graph.streets[left] == graph.streets[right]
                )
                if distance < 1.0 or (same_street and distance <= 180.0):
                    local_graph.add_edge(left, right)
        components = [sorted(component) for component in nx.connected_components(local_graph)]
        components.sort(key=lambda component: (component[0], len(component)))
        for component in components:
            key = (group, tuple(component))
            if key in severe_island_keys:
                continue
            severe_island_keys.add(key)
            own_shares = [candidate_by_row[row]["own_support_share"] for row in component]
            external_shares = [
                candidate_by_row[row]["best_external_share"] for row in component
            ]
            anomalies.append(
                TopologyAnomaly(
                    kind="severe_island",
                    severity=sum(candidate_by_row[row]["severity"] for row in component),
                    territories=(group, target),
                    row_ids=tuple(component),
                    message=(
                        "Blocco civico sostenuto soprattutto dai vicini di un altro "
                        "territorio"
                    ),
                    details={
                        "block_size": len(component),
                        "own_support_share": round(float(np.mean(own_shares)), 6),
                        "best_external_share": round(float(np.mean(external_shares)), 6),
                    },
                )
            )

    holes = _hole_anomalies(values, graph)
    anomalies.extend(holes)
    (
        street_metrics,
        street_anomalies,
        fragmentations,
        alternations,
        transitions,
        coincident_assignment_splits,
    ) = _street_metrics(values, graph, family_weights)
    anomalies.extend(street_anomalies)

    nucleus_barrier_violations = 0
    for block in _normalise_locked_blocks(locked_blocks):
        if not block:
            continue
        groups = tuple(sorted({int(values[row]) for row in block}))
        if len(groups) > 1:
            nucleus_barrier_violations += 1
            anomalies.append(
                TopologyAnomaly(
                    kind="locked_block_split",
                    severity=float(len(groups) - 1),
                    territories=groups,
                    row_ids=block,
                    message="Nucleo indivisibile spezzato fra territori",
                )
            )
    barriers = _normalise_barriers(barrier_pairs)
    for left, right in sorted(barriers):
        if int(values[left]) == int(values[right]):
            nucleus_barrier_violations += 1
            anomalies.append(
                TopologyAnomaly(
                    kind="barrier_crossing",
                    severity=1.0,
                    territories=(int(values[left]),),
                    row_ids=(left, right),
                    message="Lo stesso territorio attraversa una barriera configurata",
                )
            )

    cut_edges = [edge for edge in graph.edges if int(values[edge.left]) != int(values[edge.right])]
    cut_weight = sum(edge.weight for edge in cut_edges)
    family_mse = float(np.mean(family_errors)) if family_errors else 0.0
    vector = TopologyErrorVector(
        disconnected_components=disconnected_count,
        severe_islands=len(severe_island_keys),
        peninsulas_and_holes=peninsulas + len(holes),
        topological_interlocks=alternations,
        street_fragmentations=fragmentations,
        nucleus_barrier_violations=nucleus_barrier_violations,
        boundary_complexity=len(cut_edges),
        walking_dispersion=round(walking_dispersion, 3),
        family_balance_mse=round(family_mse, 3),
    )
    anomaly_priority = {
        "disconnected_component": 0,
        "severe_island": 1,
        "peninsula": 2,
        "hole": 2,
        "street_alternation": 3,
        "street_fragmentation": 4,
        "locked_block_split": 5,
        "barrier_crossing": 5,
    }
    anomalies.sort(
        key=lambda item: (
            anomaly_priority.get(item.kind, 9),
            -float(item.severity),
            item.territories,
            item.row_ids,
            item.street,
        )
    )
    windows = build_problem_windows(
        anomalies,
        values,
        graph,
        max_groups=problem_window_max_groups,
    )
    global_metrics = {
        "territories": len(members),
        "ordinary_territories": len([group for group in members if group not in special]),
        "special_territories": len([group for group in members if group in special]),
        "disconnected_territories": sum(
            1
            for group, metric in territory_metrics.items()
            if group not in special and len(metric.components) > 1
        ),
        "disconnected_components": disconnected_count,
        "severe_islands": len(severe_island_keys),
        "peninsulas": peninsulas,
        "holes": len(holes),
        "street_alternations": alternations,
        "street_fragmentations": fragmentations,
        "street_transitions": transitions,
        "coincident_civic_assignment_splits_audited": coincident_assignment_splits,
        "indivisible_single_civic_territories": [
            {
                "territory": int(group),
                "territory_number": int(group) + 1,
                "row": int(members[group][0]),
                "families": int(family_weights[members[group]].sum()),
                "reason": (
                    "un solo civico raggiunge almeno l'80% del target; "
                    "nucleo edilizio indivisibile"
                ),
            }
            for group in sorted(indivisible_singletons)
        ],
        "territory_level_low_coherence_clusters": territory_level_low_coherence,
        "boundary_cut_edges": len(cut_edges),
        "boundary_cut_weight": round(cut_weight, 6),
        "mean_neighbor_coherence": round(float(coherence.mean()) if len(coherence) else 1.0, 6),
        "minimum_neighbor_coherence": round(float(coherence.min()) if len(coherence) else 1.0, 6),
        "walking_maximum_m": None if walking_distances_m is None else round(walking_maximum, 3),
        "family_balance_mse": round(family_mse, 3),
    }
    return TopologyReport(
        error_vector=vector,
        anomalies=anomalies,
        territories=territory_metrics,
        streets=street_metrics,
        problem_windows=windows,
        global_metrics=global_metrics,
        method={
            **graph.method,
            "error_order": list(TopologyErrorVector.__dataclass_fields__),
            "holes": "supporto esterno >=65%, almeno tre vicini e copertura angolare",
            "peninsulas": "appendice piccola separabile da un ponte con supporto esterno",
            "indivisible_single_civic": (
                "un territorio ordinario di un solo civico con famiglie >=80% del "
                "target è escluso dalle isole locali e resta motivato nel report"
            ),
            "territory_level_low_coherence": (
                "se almeno l'80% delle famiglie a bassa coerenza appartiene a un "
                "territorio interamente compatto entro il raggio di componente, "
                "il caso è riportato come nucleo di bordo e non come isola minoritaria"
            ),
            "cross_zone_street_tokens": (
                "un civico assegnato a più territori resta nell'audit e non determina "
                "la sequenza di continuità stradale"
            ),
            "special_groups_excluded_from_rigid_errors": sorted(special),
        },
    )


def build_problem_windows(
    anomalies: Sequence[TopologyAnomaly],
    assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    *,
    max_groups: int = 6,
) -> list[ProblemWindow]:
    """Crea finestre locali senza fondere transitivamente tutta la città."""

    values = np.asarray(assignment, dtype=np.int64)
    if max_groups < 2:
        raise ValueError("max_groups deve essere almeno 2")
    cut_support: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for edge in graph.edges:
        left_group = int(values[edge.left])
        right_group = int(values[edge.right])
        if left_group == right_group:
            continue
        cut_support[left_group][right_group] += edge.weight
        cut_support[right_group][left_group] += edge.weight

    kind_rank = {
        "disconnected_component": 0,
        "severe_island": 1,
        "peninsula": 2,
        "hole": 2,
        "street_alternation": 3,
        "street_fragmentation": 4,
        "locked_block_split": 5,
        "barrier_crossing": 5,
    }
    raw_windows: dict[tuple[int, ...], dict[str, Any]] = {}
    for anchor_index, anomaly in enumerate(anomalies):
        groups = set(anomaly.territories)
        if not groups:
            groups.update(int(values[row]) for row in anomaly.row_ids)
        if len(groups) > max_groups:
            row_counts: dict[int, int] = defaultdict(int)
            for row in anomaly.row_ids:
                row_counts[int(values[row])] += 1
            groups = set(
                sorted(
                    groups,
                    key=lambda group: (-row_counts.get(group, 0), group),
                )[:max_groups]
            )
        neighbor_scores: dict[int, float] = defaultdict(float)
        for group in groups:
            for other, value in cut_support[group].items():
                if other not in groups:
                    neighbor_scores[other] += value
        for row in anomaly.row_ids:
            for neighbor in graph.neighbors[row]:
                group = int(values[neighbor.row])
                if group not in groups:
                    neighbor_scores[group] += neighbor.weight * 2.0
        for group, _ in sorted(neighbor_scores.items(), key=lambda item: (-item[1], item[0])):
            if len(groups) >= max_groups:
                break
            groups.add(group)
        minimum_groups = min(max_groups, 3 if kind_rank.get(anomaly.kind, 9) <= 2 else 2)
        if len(groups) < minimum_groups:
            # Una componente molto lontana può non avere archi entro 650 m.
            # In quel caso la finestra usa i territori geometricamente più
            # vicini, senza trasformare la loro vicinanza in connettività.
            anchor_rows = list(anomaly.row_ids)
            if not anchor_rows:
                anchor_rows = [row for row, group in enumerate(values) if int(group) in groups]
            nearest_distance: dict[int, float] = {}
            for row in anchor_rows:
                distances = np.sqrt(np.sum((graph.xy - graph.xy[row]) ** 2, axis=1))
                for other_row, distance in enumerate(distances):
                    other_group = int(values[other_row])
                    if other_group in groups:
                        continue
                    nearest_distance[other_group] = min(
                        nearest_distance.get(other_group, math.inf),
                        float(distance),
                    )
            for group, _ in sorted(nearest_distance.items(), key=lambda item: (item[1], item[0])):
                if len(groups) >= minimum_groups:
                    break
                groups.add(group)
        key = tuple(sorted(groups))
        if not key:
            continue
        related = [
            index
            for index, candidate in enumerate(anomalies)
            if set(candidate.territories) & set(key)
            or any(int(values[row]) in key for row in candidate.row_ids)
        ]
        rows = sorted({row for index in related for row in anomalies[index].row_ids})
        data = {
            "groups": key,
            "indices": tuple(related),
            "kinds": tuple(sorted({anomalies[index].kind for index in related})),
            "rows": tuple(rows),
            "priority": (
                kind_rank.get(anomaly.kind, 9),
                -float(anomaly.severity),
                min(key),
            ),
            "anchor": anchor_index,
        }
        previous = raw_windows.get(key)
        if previous is None or data["priority"] < previous["priority"]:
            raw_windows[key] = data

    ordered = sorted(raw_windows.values(), key=lambda item: (item["priority"], item["groups"]))
    windows: list[ProblemWindow] = []
    covered_priority_anchors: set[tuple[str, tuple[int, ...]]] = set()
    for item in ordered:
        signature = (
            anomalies[item["anchor"]].kind,
            tuple(sorted(anomalies[item["anchor"]].row_ids)),
        )
        if signature in covered_priority_anchors:
            continue
        covered_priority_anchors.add(signature)
        windows.append(
            ProblemWindow(
                rank=len(windows) + 1,
                territories=item["groups"],
                anomaly_indices=item["indices"],
                anomaly_kinds=item["kinds"],
                row_ids=item["rows"],
                priority=item["priority"],
            )
        )
    return windows


def evaluate_candidate(
    before_assignment: Sequence[int] | np.ndarray,
    after_assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    *,
    weights: Sequence[int] | np.ndarray | None = None,
    walking_distances_m: np.ndarray | None = None,
    target_families: int = 150,
    special_groups: Iterable[int] = (),
    locked_blocks: Iterable[Iterable[int]] | None = None,
    barrier_pairs: Iterable[tuple[int, int]] | None = None,
    require_zero_disconnected: bool = False,
    epsilon: float = 0.0,
) -> CandidateDecision:
    """Critica una proposta senza applicarla e restituisce una decisione."""

    before_values = np.asarray(before_assignment, dtype=np.int64)
    after_values = np.asarray(after_assignment, dtype=np.int64)
    if before_values.shape != after_values.shape:
        raise ValueError("prima e dopo devono coprire le stesse righe")
    common = dict(
        weights=weights,
        walking_distances_m=walking_distances_m,
        target_families=target_families,
        special_groups=special_groups,
        locked_blocks=locked_blocks,
        barrier_pairs=barrier_pairs,
    )
    before = analyze_assignment(before_values, graph, **common).error_vector
    after = analyze_assignment(after_values, graph, **common).error_vector
    return compare_error_vectors(
        before,
        after,
        require_zero_disconnected=require_zero_disconnected,
        epsilon=epsilon,
    )


def compare_error_vectors(
    before: TopologyErrorVector,
    after: TopologyErrorVector,
    *,
    require_zero_disconnected: bool = False,
    epsilon: float = 0.0,
) -> CandidateDecision:
    """Applica le regole del critico a due vettori già calcolati.

    Il rifinitore usa questa variante per non ricalcolare il rapporto dello
    stato corrente per ogni alternativa. Il criterio resta identico a
    :func:`evaluate_candidate`.
    """

    names = list(TopologyErrorVector.__dataclass_fields__)
    before_tuple = before.as_tuple()
    after_tuple = after.as_tuple()
    first_changed: str | None = None
    first_difference = 0.0
    for name, old, new in zip(names, before_tuple, after_tuple):
        if new != old:
            first_changed = name
            first_difference = float(old) - float(new)
            break

    reasons: list[str] = []
    # Le prime sei classi sono vincoli prioritari: nessuna può aumentare.
    for name, old, new in zip(names[:6], before_tuple[:6], after_tuple[:6]):
        if new > old:
            reasons.append(f"metrica prioritaria aumentata: {name} ({old} -> {new})")
    if after_tuple >= before_tuple:
        reasons.append("il vettore lessicografico non migliora")
    if first_changed is not None and first_difference <= float(epsilon):
        reasons.append(
            f"miglioramento della prima metrica modificata <= epsilon ({first_difference} <= {epsilon})"
        )
    if require_zero_disconnected and after.disconnected_components:
        reasons.append(
            f"restano {after.disconnected_components} componenti disconnesse ordinarie"
        )
    return CandidateDecision(
        accepted=not reasons,
        reasons=tuple(reasons),
        before=before,
        after=after,
        first_changed_metric=first_changed,
    )


def assert_release_topology(report: TopologyReport) -> None:
    """Blocca una release con errori topologici rigidi."""

    errors: list[str] = []
    vector = report.error_vector
    if vector.disconnected_components:
        errors.append(f"componenti disconnesse ordinarie: {vector.disconnected_components}")
    if vector.nucleus_barrier_violations:
        errors.append(f"violazioni nuclei/barriere: {vector.nucleus_barrier_violations}")
    if errors:
        raise TopologyValidationError("Verifica topologica fallita: " + "; ".join(errors))
