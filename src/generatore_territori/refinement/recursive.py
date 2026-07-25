"""Rifinitore adattivo a finestre con critico e verificatore indipendenti.

Il generatore di alternative non decide mai da solo. Ogni proposta viene prima
misurata dal critico lessicografico e poi controllata da un verificatore rigido.
Soltanto lo stato migliore che supera entrambi viene applicato.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from generatore_territori.topology import (
    CandidateDecision,
    TopologyErrorVector,
    TopologyGraph,
    TopologyReport,
    analyze_assignment,
    compare_error_vectors,
    territory_components,
)


GroupValidator = Callable[[Sequence[int], int, bool], bool | tuple[bool, str]]


@dataclass(frozen=True)
class RefinerConfig:
    ideal_min_families: int = 120
    ideal_max_families: int = 180
    relaxed_min_families: int = 110
    relaxed_max_families: int = 200
    target_families: int = 150
    maximum_iterations: int = 16
    # Nessun limite di parete per default: un cutoff temporale puo interrompere
    # due esecuzioni identiche in iterazioni diverse. Il limite resta
    # disponibile come salvaguardia esplicita, ma la ripetibilita usa il budget
    # deterministico di iterazioni/proposte.
    time_limit_s: float | None = None
    epsilon: float = 0.0
    maximum_proposals_per_iteration: int = 120
    maximum_anomaly_blocks_per_iteration: int = 16
    maximum_anomaly_proposals_per_block: int = 8
    maximum_street_run_blocks_per_iteration: int = 24
    maximum_street_run_proposals_per_block: int = 5
    problem_window_max_groups: int = 12
    natural_block_max_families: int = 70
    exchange_block_combinations: int = 24
    rotation_proposals_per_component: int = 36
    street_solution_limit: int = 6
    maximum_street_groups: int = 10
    maximum_streets_per_iteration: int = 3
    walking_diameter_limit_m: float = 3_000.0
    straight_diameter_limit_m: float = 3_000.0
    allow_automatic_special_regions: bool = True
    automatic_special_max_families: int = 20
    automatic_special_isolation_m: float = 900.0
    continue_after_zero_disconnected: bool = True

    def __post_init__(self) -> None:
        if self.relaxed_min_families <= 0:
            raise ValueError("relaxed_min_families deve essere positivo")
        if self.relaxed_min_families > self.relaxed_max_families:
            raise ValueError("intervallo rilassato non valido")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations deve essere almeno 1")
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError("time_limit_s deve essere positivo oppure None")
        if self.problem_window_max_groups < 3:
            raise ValueError("problem_window_max_groups deve essere almeno 3")
        if self.maximum_anomaly_blocks_per_iteration < 1:
            raise ValueError("maximum_anomaly_blocks_per_iteration deve essere almeno 1")
        if self.maximum_anomaly_proposals_per_block < 1:
            raise ValueError("maximum_anomaly_proposals_per_block deve essere almeno 1")
        if self.maximum_street_run_blocks_per_iteration < 1:
            raise ValueError("maximum_street_run_blocks_per_iteration deve essere almeno 1")
        if self.maximum_street_run_proposals_per_block < 1:
            raise ValueError("maximum_street_run_proposals_per_block deve essere almeno 1")


@dataclass
class RefinementProposal:
    proposal_id: str
    kind: str
    assignment: np.ndarray
    territories: tuple[int, ...]
    moved_rows: tuple[int, ...]
    reason: str
    special_groups: frozenset[int]
    special_labels: dict[int, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RefinementAuditEntry:
    iteration: int
    proposal_id: str
    kind: str
    outcome: str
    reason: str
    territories: tuple[int, ...]
    moved_rows: tuple[int, ...]
    before_state: str
    proposed_state: str
    before_vector: TopologyErrorVector
    after_vector: TopologyErrorVector | None
    first_changed_metric: str | None
    critic_reasons: tuple[str, ...]
    verifier_reasons: tuple[str, ...]
    rollback: bool
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["territories"] = list(self.territories)
        payload["territory_numbers"] = [group + 1 for group in self.territories]
        payload["moved_rows"] = list(self.moved_rows)
        payload["before_vector"] = self.before_vector.to_dict()
        payload["after_vector"] = (
            None if self.after_vector is None else self.after_vector.to_dict()
        )
        payload["critic_reasons"] = list(self.critic_reasons)
        payload["verifier_reasons"] = list(self.verifier_reasons)
        payload["details"] = dict(self.details)
        return payload


@dataclass
class RecursiveRefinementResult:
    assignment: np.ndarray
    special_groups: frozenset[int]
    special_labels: dict[int, str]
    initial_report: TopologyReport
    final_report: TopologyReport
    audit: list[RefinementAuditEntry]
    visited_states: tuple[str, ...]
    iterations: int
    accepted: int
    rejected: int
    cycle_rejections: int
    stop_reason: str
    elapsed_s: float

    def summary(self) -> dict[str, Any]:
        initial = self.initial_report.error_vector
        final = self.final_report.error_vector
        return {
            "initial_error_vector": initial.to_dict(),
            "final_error_vector": final.to_dict(),
            "iterations": self.iterations,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "cycle_rejections": self.cycle_rejections,
            "visited_states": len(self.visited_states),
            "stop_reason": self.stop_reason,
            "elapsed_s": round(self.elapsed_s, 6),
            "special_groups": sorted(self.special_groups),
            "special_territory_numbers": [group + 1 for group in sorted(self.special_groups)],
        }


@dataclass(frozen=True)
class _Context:
    graph: TopologyGraph
    weights: np.ndarray
    walking_distances_m: np.ndarray | None
    locked_blocks: tuple[tuple[int, ...], ...]
    protected_rows: frozenset[int]
    barrier_pairs: tuple[tuple[int, int], ...]
    config: RefinerConfig
    group_validator: GroupValidator | None


def assignment_fingerprint(
    assignment: Sequence[int] | np.ndarray,
    special_groups: Iterable[int] = (),
) -> str:
    """Hash dello stato basato sul contenuto, non su percorsi o ID di file."""

    values = np.asarray(assignment, dtype="<i8")
    digest = hashlib.sha256()
    digest.update(values.tobytes(order="C"))
    digest.update(b"|special|")
    for group in sorted({int(value) for value in special_groups}):
        digest.update(int(group).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def _members(assignment: np.ndarray) -> dict[int, list[int]]:
    output: dict[int, list[int]] = defaultdict(list)
    for row, group in enumerate(assignment):
        output[int(group)].append(int(row))
    return dict(output)


def _union_find_blocks(
    assignment: np.ndarray,
    graph: TopologyGraph,
    weights: np.ndarray,
    maximum_families: int,
    locked_blocks: Sequence[Sequence[int]],
) -> list[list[int]]:
    size = len(assignment)
    parent = list(range(size))
    totals = weights.astype(np.int64).copy()

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int, *, forced: bool = False) -> None:
        root_left = find(int(left))
        root_right = find(int(right))
        if root_left == root_right:
            return
        if int(assignment[left]) != int(assignment[right]):
            return
        if not forced and int(totals[root_left] + totals[root_right]) > maximum_families:
            return
        if root_left > root_right:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        totals[root_left] += totals[root_right]

    for block in locked_blocks:
        rows = sorted({int(row) for row in block})
        for left, right in zip(rows, rows[1:]):
            union(left, right, forced=True)

    coordinate_groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for row, point in enumerate(graph.xy):
        coordinate_groups[
            (int(assignment[row]), round(float(point[0]) * 10), round(float(point[1]) * 10))
        ].append(row)
    for rows in coordinate_groups.values():
        for left, right in zip(sorted(rows), sorted(rows)[1:]):
            union(left, right)

    for street, segments in sorted(graph.street_segments.items()):
        if not street:
            continue
        for segment in segments:
            for left, right in zip(segment, segment[1:]):
                if int(assignment[left]) != int(assignment[right]):
                    continue
                distance = float(np.linalg.norm(graph.xy[left] - graph.xy[right]))
                if distance <= 180.0:
                    union(left, right)

    blocks: dict[int, list[int]] = defaultdict(list)
    for row in range(size):
        blocks[find(row)].append(row)
    return sorted(
        (sorted(rows) for rows in blocks.values()),
        key=lambda rows: (int(assignment[rows[0]]), min(rows), len(rows)),
    )


def build_natural_blocks(
    assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    weights: Sequence[int] | np.ndarray,
    *,
    maximum_families: int = 70,
    locked_blocks: Iterable[Iterable[int]] | None = None,
) -> list[list[int]]:
    """Crea blocchi mobili senza spezzare civici, coordinate o nuclei bloccati."""

    values = np.asarray(assignment, dtype=np.int64)
    family_weights = np.asarray(weights, dtype=np.int64)
    if values.shape != family_weights.shape or len(values) != len(graph.xy):
        raise ValueError("assignment, weights e grafo non sono allineati")
    locked = tuple(tuple(sorted({int(row) for row in block})) for block in (locked_blocks or ()))
    return _union_find_blocks(
        values,
        graph,
        family_weights,
        int(maximum_families),
        locked,
    )


def _group_total(rows: Sequence[int], weights: np.ndarray) -> int:
    return int(weights[np.asarray(rows, dtype=int)].sum()) if rows else 0


def _call_group_validator(
    validator: GroupValidator | None,
    rows: Sequence[int],
    group: int,
    special: bool,
) -> tuple[bool, str]:
    if validator is None:
        return True, ""
    result = validator(rows, group, special)
    if isinstance(result, tuple):
        return bool(result[0]), str(result[1])
    return bool(result), "validatore esterno non approva il territorio"


def _quick_group_valid(
    rows: Sequence[int],
    group: int,
    special_groups: frozenset[int],
    context: _Context,
) -> bool:
    ids = sorted({int(row) for row in rows})
    if not ids:
        return False
    special = group in special_groups
    total = _group_total(ids, context.weights)
    if not special:
        indivisible = len(ids) == 1 and total > context.config.relaxed_max_families
        if not indivisible and not (
            context.config.relaxed_min_families
            <= total
            <= context.config.relaxed_max_families
        ):
            return False
        if len(territory_components(ids, context.graph)) != 1:
            return False
        points = context.graph.xy[ids]
        if len(points) > 1:
            delta = points[:, None, :] - points[None, :, :]
            diameter = float(np.sqrt(np.sum(delta * delta, axis=2)).max())
            if diameter > context.config.straight_diameter_limit_m:
                return False
        if context.walking_distances_m is not None:
            matrix = context.walking_distances_m[np.ix_(ids, ids)]
            if not np.isfinite(matrix).all():
                return False
            if float(matrix.max()) > context.config.walking_diameter_limit_m:
                return False
    external_ok, _ = _call_group_validator(context.group_validator, ids, group, special)
    return external_ok


def _problem_groups(
    source: int,
    report: TopologyReport,
    assignment: np.ndarray,
    graph: TopologyGraph,
    maximum: int,
) -> tuple[int, ...]:
    groups = {int(source)}
    for window in report.problem_windows:
        if source not in window.territories:
            continue
        for group in window.territories:
            if len(groups) >= maximum:
                break
            groups.add(int(group))
    for anomaly in report.anomalies:
        if source not in anomaly.territories:
            continue
        for group in anomaly.territories:
            if len(groups) >= maximum:
                break
            groups.add(int(group))
    if len(groups) < min(4, maximum):
        source_rows = np.flatnonzero(assignment == source)
        nearest: dict[int, float] = {}
        for row in source_rows:
            distances = np.sqrt(np.sum((graph.xy - graph.xy[int(row)]) ** 2, axis=1))
            for other, distance in enumerate(distances):
                target = int(assignment[other])
                if target in groups:
                    continue
                nearest[target] = min(nearest.get(target, math.inf), float(distance))
        for group, _ in sorted(nearest.items(), key=lambda item: (item[1], item[0])):
            groups.add(group)
            if len(groups) >= min(4, maximum):
                break
    return tuple(sorted(groups))


def _proposal_identifier(kind: str, *parts: object) -> str:
    material = "|".join([kind, *(str(part) for part in parts)])
    return f"{kind}:{hashlib.sha256(material.encode()).hexdigest()[:16]}"


def _candidate_block_combinations(
    blocks: Sequence[Sequence[int]],
    weights: np.ndarray,
    limit: int,
) -> list[list[int]]:
    output = [list(block) for block in blocks]
    for left, right in combinations(blocks, 2):
        output.append(sorted({*left, *right}))
        if len(output) >= limit:
            break
    output.sort(
        key=lambda rows: (_group_total(rows, weights), len(rows), tuple(rows))
    )
    return output[:limit]


class _AlternativeGenerator:
    def __init__(self, context: _Context) -> None:
        self.context = context

    def generate(
        self,
        assignment: np.ndarray,
        report: TopologyReport,
        special_groups: frozenset[int],
        special_labels: Mapping[int, str],
    ) -> list[RefinementProposal]:
        members = _members(assignment)
        blocks = build_natural_blocks(
            assignment,
            self.context.graph,
            self.context.weights,
            maximum_families=self.context.config.natural_block_max_families,
            locked_blocks=self.context.locked_blocks,
        )
        by_group: dict[int, list[list[int]]] = defaultdict(list)
        for block in blocks:
            by_group[int(assignment[block[0]])].append(block)

        component_proposals: list[RefinementProposal] = []
        disconnected_groups = [
            group
            for group, metrics in sorted(report.territories.items())
            if not metrics.special and len(metrics.components) > 1
        ]
        for source in disconnected_groups:
            metrics = report.territories[source]
            window = _problem_groups(
                source,
                report,
                assignment,
                self.context.graph,
                self.context.config.problem_window_max_groups,
            )
            for component in metrics.components[1:]:
                component_proposals.extend(
                    self._for_component(
                        assignment,
                        source,
                        list(component),
                        window,
                        members,
                        by_group,
                        special_groups,
                        special_labels,
                    )
                )

        anomaly_proposals = self._anomaly_block_proposals(
            assignment,
            report,
            members,
            by_group,
            blocks,
            special_groups,
            special_labels,
        )
        street_run_proposals = self._street_run_block_proposals(
            assignment,
            report,
            members,
            by_group,
            blocks,
            special_groups,
            special_labels,
        )
        street_proposals = self._street_repartitions(
            assignment,
            report,
            special_groups,
            disconnected_groups,
        )
        priority = {
            "component_transfer": 0,
            "component_exchange": 1,
            "three_group_rotation": 2,
            "automatic_special_region": 3,
            "anomaly_block_transfer": 4,
            "street_run_transfer": 5,
            "anomaly_block_exchange": 6,
            "street_run_exchange": 7,
            "anomaly_block_rotation": 8,
            "street_run_rotation": 9,
            "street_repartition": 10,
        }
        proposals = (
            component_proposals
            + anomaly_proposals
            + street_run_proposals
            + street_proposals
        )
        unique: dict[str, RefinementProposal] = {}
        for proposal in proposals:
            state = assignment_fingerprint(proposal.assignment, proposal.special_groups)
            existing = unique.get(state)
            if existing is None or (
                priority.get(proposal.kind, 9), proposal.proposal_id
            ) < (
                priority.get(existing.kind, 9), existing.proposal_id
            ):
                unique[state] = proposal
        ordered = sorted(
            unique.values(),
            key=lambda proposal: (
                priority.get(proposal.kind, 9),
                proposal.territories,
                len(proposal.moved_rows),
                proposal.proposal_id,
            ),
        )
        return ordered[: self.context.config.maximum_proposals_per_iteration]

    def _anomaly_block_proposals(
        self,
        assignment: np.ndarray,
        report: TopologyReport,
        members: Mapping[int, list[int]],
        blocks_by_group: Mapping[int, list[list[int]]],
        natural_blocks: Sequence[Sequence[int]],
        special_groups: frozenset[int],
        special_labels: Mapping[int, str],
    ) -> list[RefinementProposal]:
        """Muove blocchi naturali che spiegano isole, buchi o penisole.

        Le stesse primitive usate per le componenti disconnesse vengono
        riutilizzate soltanto sulla fascia anomala. La connettività del nucleo
        sorgente viene comunque verificata prima di generare la proposta.
        """

        movable_kinds = {"severe_island", "hole", "peninsula"}
        block_by_row = {
            int(row): tuple(int(value) for value in block)
            for block in natural_blocks
            for row in block
        }
        block_context: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
        for anomaly in report.anomalies:
            if anomaly.kind not in movable_kinds:
                continue
            for row in anomaly.row_ids:
                source = int(assignment[row])
                if source in special_groups:
                    continue
                block = block_by_row.get(int(row), (int(row),))
                key = (source, block)
                item = block_context.setdefault(
                    key,
                    {
                        "kinds": [],
                        "territories": [],
                        "rows": [],
                        "severity": 0.0,
                    },
                )
                if anomaly.kind not in item["kinds"]:
                    item["kinds"].append(anomaly.kind)
                for territory in anomaly.territories:
                    territory = int(territory)
                    if territory != source and territory not in item["territories"]:
                        item["territories"].append(territory)
                item["rows"].extend(int(value) for value in anomaly.row_ids)
                item["severity"] = max(float(item["severity"]), float(anomaly.severity))

        ranked = sorted(
            block_context.items(),
            key=lambda item: (
                -float(item[1]["severity"]),
                item[0][0],
                item[0][1],
            ),
        )[: self.context.config.maximum_anomaly_blocks_per_iteration]
        output: list[RefinementProposal] = []
        kind_map = {
            "component_transfer": "anomaly_block_transfer",
            "component_exchange": "anomaly_block_exchange",
            "three_group_rotation": "anomaly_block_rotation",
        }
        for (source, block), metadata in ranked:
            nearby = _problem_groups(
                source,
                report,
                assignment,
                self.context.graph,
                self.context.config.problem_window_max_groups,
            )
            window = tuple(
                dict.fromkeys(
                    [
                        *metadata["territories"],
                        *nearby,
                    ]
                )
            )
            generated = self._for_component(
                assignment,
                source,
                list(block),
                window,
                members,
                blocks_by_group,
                special_groups,
                special_labels,
            )
            converted: list[RefinementProposal] = []
            for proposal in generated:
                new_kind = kind_map.get(proposal.kind, proposal.kind)
                details = {
                    **proposal.details,
                    "anomaly_kinds": list(metadata["kinds"]),
                    "anomaly_rows": sorted(set(metadata["rows"])),
                    "natural_block_rows": list(block),
                }
                converted.append(
                    replace(
                        proposal,
                        proposal_id=_proposal_identifier(
                            new_kind,
                            tuple(metadata["kinds"]),
                            proposal.proposal_id,
                        ),
                        kind=new_kind,
                        reason=(
                            "Correzione della fascia di confine per "
                            f"{', '.join(metadata['kinds'])}: il civico viene mosso "
                            "insieme al suo blocco naturale"
                        ),
                        details=details,
                    )
                )
            converted.sort(
                key=lambda proposal: (
                    {
                        "anomaly_block_transfer": 0,
                        "anomaly_block_exchange": 1,
                        "anomaly_block_rotation": 2,
                        "automatic_special_region": 3,
                    }.get(proposal.kind, 9),
                    len(proposal.moved_rows),
                    proposal.proposal_id,
                )
            )
            output.extend(
                converted[: self.context.config.maximum_anomaly_proposals_per_block]
            )
        return output

    def _street_run_block_proposals(
        self,
        assignment: np.ndarray,
        report: TopologyReport,
        members: Mapping[int, list[int]],
        blocks_by_group: Mapping[int, list[list[int]]],
        natural_blocks: Sequence[Sequence[int]],
        special_groups: frozenset[int],
        special_labels: Mapping[int, str],
    ) -> list[RefinementProposal]:
        """Genera correzioni locali per i run A-B-A senza rifare tutta la via."""

        block_by_row = {
            int(row): tuple(int(value) for value in block)
            for block in natural_blocks
            for row in block
        }
        candidates: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
        for street, metrics in sorted(
            report.streets.items(),
            key=lambda item: (-item[1].alternating_windows, -item[1].fragmentations, item[0]),
        ):
            if metrics.fragmentations <= 0:
                continue
            for segment in self.context.graph.street_segments.get(street, ()):
                tokens: list[tuple[int, list[int]] | None] = []
                position = 0
                while position < len(segment):
                    row = int(segment[position])
                    key = str(self.context.graph.civic_keys[row])
                    token_rows = [row]
                    position += 1
                    while (
                        key
                        and position < len(segment)
                        and str(self.context.graph.civic_keys[int(segment[position])]) == key
                    ):
                        token_rows.append(int(segment[position]))
                        position += 1
                    groups = {int(assignment[value]) for value in token_rows}
                    # I civici cross-zone divisi restano una barriera di audit:
                    # non vengono fusi né spostati dal correttore stradale.
                    if len(groups) != 1:
                        tokens.append(None)
                    else:
                        tokens.append((next(iter(groups)), token_rows))

                sequences: list[list[tuple[int, list[int]]]] = []
                current: list[tuple[int, list[int]]] = []
                for token in tokens:
                    if token is None:
                        if current:
                            sequences.append(current)
                            current = []
                        continue
                    current.append(token)
                if current:
                    sequences.append(current)

                for sequence in sequences:
                    if len(sequence) < 3:
                        continue
                    runs: list[dict[str, Any]] = []
                    for group, rows in sequence:
                        if runs and int(runs[-1]["group"]) == group:
                            runs[-1]["rows"].extend(rows)
                        else:
                            runs.append({"group": group, "rows": list(rows)})
                    counts: dict[int, int] = defaultdict(int)
                    for run in runs:
                        counts[int(run["group"])] += 1
                    if not any(value > 1 for value in counts.values()):
                        continue
                    for index, run in enumerate(runs):
                        source = int(run["group"])
                        if source in special_groups:
                            continue
                        adjacent: list[int] = []
                        if index > 0:
                            adjacent.append(int(runs[index - 1]["group"]))
                        if index + 1 < len(runs):
                            adjacent.append(int(runs[index + 1]["group"]))
                        adjacent = list(dict.fromkeys(group for group in adjacent if group != source))
                        if not adjacent:
                            continue
                        block_rows = sorted(
                            {
                                value
                                for row in run["rows"]
                                for value in block_by_row.get(int(row), (int(row),))
                            }
                        )
                        if not block_rows or any(int(assignment[row]) != source for row in block_rows):
                            continue
                        block_total = _group_total(block_rows, self.context.weights)
                        if block_total > self.context.config.natural_block_max_families:
                            continue
                        surrounded = (
                            index > 0
                            and index + 1 < len(runs)
                            and int(runs[index - 1]["group"])
                            == int(runs[index + 1]["group"])
                        )
                        key = (source, tuple(block_rows))
                        score = (
                            int(surrounded),
                            int(metrics.alternating_windows),
                            int(metrics.fragmentations),
                            -block_total,
                        )
                        previous = candidates.get(key)
                        if previous is None or score > previous["score"]:
                            candidates[key] = {
                                "street": street,
                                "targets": adjacent,
                                "score": score,
                                "surrounded": surrounded,
                                "run_rows": sorted(run["rows"]),
                                "fragmentations": int(metrics.fragmentations),
                            }

        ranked = sorted(
            candidates.items(),
            key=lambda item: (
                tuple(-value for value in item[1]["score"]),
                item[1]["street"],
                item[0][0],
                item[0][1],
            ),
        )[: self.context.config.maximum_street_run_blocks_per_iteration]
        output: list[RefinementProposal] = []
        kind_map = {
            "component_transfer": "street_run_transfer",
            "component_exchange": "street_run_exchange",
            "three_group_rotation": "street_run_rotation",
        }
        for (source, block), metadata in ranked:
            nearby = _problem_groups(
                source,
                report,
                assignment,
                self.context.graph,
                self.context.config.problem_window_max_groups,
            )
            window = tuple(dict.fromkeys([*metadata["targets"], *nearby]))
            generated = self._for_component(
                assignment,
                source,
                list(block),
                window,
                members,
                blocks_by_group,
                special_groups,
                special_labels,
            )
            converted: list[RefinementProposal] = []
            for proposal in generated:
                if proposal.kind == "automatic_special_region":
                    continue
                new_kind = kind_map.get(proposal.kind, proposal.kind)
                converted.append(
                    replace(
                        proposal,
                        proposal_id=_proposal_identifier(
                            new_kind,
                            metadata["street"],
                            tuple(block),
                            proposal.proposal_id,
                        ),
                        kind=new_kind,
                        reason=(
                            f"Ricostruzione locale della continuità di {metadata['street']}: "
                            "spostamento dell'intero blocco civico del run anomalo"
                        ),
                        details={
                            **proposal.details,
                            "street": metadata["street"],
                            "street_run_rows": metadata["run_rows"],
                            "natural_block_rows": list(block),
                            "surrounded_run": bool(metadata["surrounded"]),
                            "fragmentations_before": metadata["fragmentations"],
                        },
                    )
                )
            converted.sort(
                key=lambda proposal: (
                    {
                        "street_run_transfer": 0,
                        "street_run_exchange": 1,
                        "street_run_rotation": 2,
                    }.get(proposal.kind, 9),
                    len(proposal.moved_rows),
                    proposal.proposal_id,
                )
            )
            output.extend(
                converted[: self.context.config.maximum_street_run_proposals_per_block]
            )
        return output

    def _for_component(
        self,
        assignment: np.ndarray,
        source: int,
        component: list[int],
        window: Sequence[int],
        members: Mapping[int, list[int]],
        blocks_by_group: Mapping[int, list[list[int]]],
        special_groups: frozenset[int],
        special_labels: Mapping[int, str],
    ) -> list[RefinementProposal]:
        proposals: list[RefinementProposal] = []
        component_set = set(component)
        source_remaining = [row for row in members[source] if row not in component_set]
        component_total = _group_total(component, self.context.weights)

        for target in window:
            if target == source or target in special_groups or target not in members:
                continue
            trial = assignment.copy()
            trial[component] = target
            target_rows = members[target] + component
            if _quick_group_valid(source_remaining, source, special_groups, self.context) and _quick_group_valid(
                target_rows, target, special_groups, self.context
            ):
                proposals.append(
                    RefinementProposal(
                        proposal_id=_proposal_identifier(
                            "component_transfer", source, target, tuple(component)
                        ),
                        kind="component_transfer",
                        assignment=trial,
                        territories=tuple(sorted((source, target))),
                        moved_rows=tuple(sorted(component)),
                        reason=(
                            "Trasferimento integrale di una componente naturale; "
                            "nessun civico del blocco viene spezzato"
                        ),
                        special_groups=special_groups,
                        details={
                            "source": source,
                            "target": target,
                            "component_families": component_total,
                        },
                    )
                )

        exchange_count = 0
        for target in window:
            if target == source or target in special_groups or target not in members:
                continue
            target_blocks = _candidate_block_combinations(
                blocks_by_group.get(target, ()),
                self.context.weights,
                self.context.config.exchange_block_combinations,
            )
            for target_block in target_blocks:
                target_set = set(target_block)
                source_new = source_remaining + target_block
                target_new = [row for row in members[target] if row not in target_set] + component
                if not _quick_group_valid(source_new, source, special_groups, self.context):
                    continue
                if not _quick_group_valid(target_new, target, special_groups, self.context):
                    continue
                trial = assignment.copy()
                trial[component] = target
                trial[target_block] = source
                moved = tuple(sorted({*component, *target_block}))
                proposals.append(
                    RefinementProposal(
                        proposal_id=_proposal_identifier(
                            "component_exchange",
                            source,
                            target,
                            tuple(component),
                            tuple(target_block),
                        ),
                        kind="component_exchange",
                        assignment=trial,
                        territories=tuple(sorted((source, target))),
                        moved_rows=moved,
                        reason=(
                            "Scambio di blocchi naturali per ricucire la componente "
                            "senza comprare il miglioramento con il bilanciamento"
                        ),
                        special_groups=special_groups,
                        details={
                            "source": source,
                            "target": target,
                            "component_rows": list(component),
                            "counter_block_rows": list(target_block),
                        },
                    )
                )
                exchange_count += 1
                if exchange_count >= self.context.config.exchange_block_combinations:
                    break
            if exchange_count >= self.context.config.exchange_block_combinations:
                break

        rotation_count = 0
        for destination in window:
            if (
                destination == source
                or destination in special_groups
                or destination not in members
            ):
                continue
            destination_blocks = _candidate_block_combinations(
                blocks_by_group.get(destination, ()),
                self.context.weights,
                min(10, self.context.config.exchange_block_combinations),
            )
            for donor in window:
                if (
                    donor in {source, destination}
                    or donor in special_groups
                    or donor not in members
                ):
                    continue
                donor_blocks = _candidate_block_combinations(
                    blocks_by_group.get(donor, ()),
                    self.context.weights,
                    min(10, self.context.config.exchange_block_combinations),
                )
                for donor_block in donor_blocks:
                    if not _quick_group_valid(
                        source_remaining + donor_block,
                        source,
                        special_groups,
                        self.context,
                    ):
                        continue
                    donor_set = set(donor_block)
                    for destination_block in destination_blocks:
                        destination_set = set(destination_block)
                        destination_new = [
                            row for row in members[destination] if row not in destination_set
                        ] + component
                        donor_new = [
                            row for row in members[donor] if row not in donor_set
                        ] + destination_block
                        if not _quick_group_valid(
                            destination_new,
                            destination,
                            special_groups,
                            self.context,
                        ):
                            continue
                        if not _quick_group_valid(
                            donor_new,
                            donor,
                            special_groups,
                            self.context,
                        ):
                            continue
                        trial = assignment.copy()
                        trial[component] = destination
                        trial[donor_block] = source
                        trial[destination_block] = donor
                        moved = tuple(
                            sorted({*component, *donor_block, *destination_block})
                        )
                        proposals.append(
                            RefinementProposal(
                                proposal_id=_proposal_identifier(
                                    "three_group_rotation",
                                    source,
                                    donor,
                                    destination,
                                    tuple(component),
                                    tuple(donor_block),
                                    tuple(destination_block),
                                ),
                                kind="three_group_rotation",
                                assignment=trial,
                                territories=tuple(sorted((source, donor, destination))),
                                moved_rows=moved,
                                reason=(
                                    "Rotazione multi-territorio: componente A→C, "
                                    "blocco B→A e blocco C→B"
                                ),
                                special_groups=special_groups,
                                details={
                                    "source": source,
                                    "donor": donor,
                                    "destination": destination,
                                    "component_rows": list(component),
                                    "donor_block_rows": list(donor_block),
                                    "destination_block_rows": list(destination_block),
                                },
                            )
                        )
                        rotation_count += 1
                        if (
                            rotation_count
                            >= self.context.config.rotation_proposals_per_component
                        ):
                            break
                    if rotation_count >= self.context.config.rotation_proposals_per_component:
                        break
                if rotation_count >= self.context.config.rotation_proposals_per_component:
                    break
            if rotation_count >= self.context.config.rotation_proposals_per_component:
                break

        if (
            self.context.config.allow_automatic_special_regions
            and component_total <= self.context.config.automatic_special_max_families
            and _quick_group_valid(source_remaining, source, special_groups, self.context)
        ):
            outside = [row for row in range(len(assignment)) if row not in component_set]
            minimum_distance = math.inf
            if outside:
                delta = (
                    self.context.graph.xy[np.asarray(component), None, :]
                    - self.context.graph.xy[np.asarray(outside), :]
                )
                minimum_distance = float(np.sqrt(np.sum(delta * delta, axis=2)).min())
            if minimum_distance > self.context.config.automatic_special_isolation_m:
                new_group = int(assignment.max()) + 1
                trial = assignment.copy()
                trial[component] = new_group
                new_special = frozenset({*special_groups, new_group})
                label = "Territorio speciale: nucleo isolato automatico"
                proposals.append(
                    RefinementProposal(
                        proposal_id=_proposal_identifier(
                            "automatic_special_region", source, new_group, tuple(component)
                        ),
                        kind="automatic_special_region",
                        assignment=trial,
                        territories=(source, new_group),
                        moved_rows=tuple(sorted(component)),
                        reason=(
                            "Nucleo sotto soglia privo di qualunque continuità entro "
                            f"{minimum_distance:.1f} m; eccezione esplicita e motivata"
                        ),
                        special_groups=new_special,
                        special_labels={**special_labels, new_group: label},
                        details={
                            "source": source,
                            "new_special_group": new_group,
                            "component_families": component_total,
                            "minimum_distance_m": round(minimum_distance, 3),
                        },
                    )
                )
        return proposals

    def _street_repartitions(
        self,
        assignment: np.ndarray,
        report: TopologyReport,
        special_groups: frozenset[int],
        disconnected_groups: Sequence[int],
    ) -> list[RefinementProposal]:
        candidates: list[tuple[int, str, list[int]]] = []
        disconnected = set(disconnected_groups)
        for street, segments in sorted(self.context.graph.street_segments.items()):
            for segment in segments:
                sequence = [int(assignment[row]) for row in segment]
                if len(sequence) < 4:
                    continue
                runs = [sequence[0]]
                for group in sequence[1:]:
                    if group != runs[-1]:
                        runs.append(group)
                counts: dict[int, int] = defaultdict(int)
                for group in runs:
                    counts[group] += 1
                fragmentation = sum(value - 1 for value in counts.values() if value > 1)
                if fragmentation <= 0:
                    continue
                groups = set(sequence)
                if disconnected and not groups.intersection(disconnected):
                    continue
                candidates.append((fragmentation, street, list(segment)))
        if not candidates and not disconnected:
            for street, segments in sorted(self.context.graph.street_segments.items()):
                for segment in segments:
                    sequence = [int(assignment[row]) for row in segment]
                    if len(sequence) < 4:
                        continue
                    runs = [sequence[0]]
                    for group in sequence[1:]:
                        if group != runs[-1]:
                            runs.append(group)
                    counts: dict[int, int] = defaultdict(int)
                    for group in runs:
                        counts[group] += 1
                    fragmentation = sum(value - 1 for value in counts.values() if value > 1)
                    if fragmentation > 0:
                        candidates.append((fragmentation, street, list(segment)))
        candidates.sort(key=lambda item: (-item[0], item[1], tuple(item[2])))
        output: list[RefinementProposal] = []
        for fragmentation, street, segment in candidates[
            : self.context.config.maximum_streets_per_iteration
        ]:
            output.extend(
                self._partition_street_segment(
                    assignment,
                    street,
                    segment,
                    fragmentation,
                    special_groups,
                )
            )
        return output

    def _partition_street_segment(
        self,
        assignment: np.ndarray,
        street: str,
        segment: list[int],
        fragmentation: int,
        special_groups: frozenset[int],
    ) -> list[RefinementProposal]:
        groups = sorted({int(assignment[row]) for row in segment})
        if (
            len(groups) < 2
            or len(groups) > self.context.config.maximum_street_groups
            or any(group in special_groups for group in groups)
        ):
            return []
        members = _members(assignment)
        segment_set = set(segment)
        fixed = {
            group: [row for row in members[group] if row not in segment_set]
            for group in groups
        }

        tokens: list[list[int]] = []
        for row in segment:
            if (
                tokens
                and str(self.context.graph.civic_keys[tokens[-1][0]])
                and self.context.graph.civic_keys[tokens[-1][0]]
                == self.context.graph.civic_keys[row]
            ):
                tokens[-1].append(row)
            else:
                tokens.append([row])
        if len(tokens) < len(groups):
            return []
        token_totals = [
            _group_total(token, self.context.weights) for token in tokens
        ]
        prefix = np.concatenate(([0], np.cumsum(token_totals, dtype=np.int64)))
        feasible: dict[tuple[int, int], list[tuple[int, tuple[float, ...]]]] = defaultdict(list)
        edge_lookup: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for edge in self.context.graph.edges:
            edge_lookup[edge.left].append((edge.right, edge.weight))
            edge_lookup[edge.right].append((edge.left, edge.weight))

        for group in groups:
            base = fixed[group]
            for start in range(len(tokens)):
                for end in range(start + 1, len(tokens) + 1):
                    interval_total = int(prefix[end] - prefix[start])
                    total = _group_total(base, self.context.weights) + interval_total
                    if total > self.context.config.relaxed_max_families:
                        break
                    if total < self.context.config.relaxed_min_families:
                        continue
                    rows = base + [row for token in tokens[start:end] for row in token]
                    if not _quick_group_valid(rows, group, special_groups, self.context):
                        continue
                    row_set = set(rows)
                    internal_support = 0.0
                    for row in row_set:
                        for other, weight in edge_lookup.get(row, ()):
                            if other in row_set and row < other:
                                internal_support += float(weight)
                    moved = sum(
                        int(self.context.weights[row])
                        for token in tokens[start:end]
                        for row in token
                        if int(assignment[row]) != group
                    )
                    balance = (total - self.context.config.target_families) ** 2
                    link_distance = 0.0
                    interval_rows = [row for token in tokens[start:end] for row in token]
                    if base and interval_rows:
                        delta = (
                            self.context.graph.xy[np.asarray(base), None, :]
                            - self.context.graph.xy[np.asarray(interval_rows), :]
                        )
                        link_distance = float(np.sqrt(np.sum(delta * delta, axis=2)).min())
                    features = (
                        -round(internal_support, 6),
                        round(link_distance, 3),
                        float(balance),
                        float(moved),
                    )
                    feasible[(group, start)].append((end, features))

        modes = (
            (0, 1, 2, 3),
            (3, 0, 1, 2),
            (2, 0, 1, 3),
        )
        assignments: dict[str, RefinementProposal] = {}
        for mode in modes:
            states: dict[
                tuple[int, int],
                list[tuple[tuple[float, ...], tuple[tuple[int, int, int], ...]]],
            ] = {(0, 0): [((0.0, 0.0, 0.0, 0.0), tuple())]}
            for _ in range(len(groups)):
                next_states: dict[
                    tuple[int, int],
                    list[tuple[tuple[float, ...], tuple[tuple[int, int, int], ...]]],
                ] = defaultdict(list)
                for (mask, position), partials in states.items():
                    for group_position, group in enumerate(groups):
                        bit = 1 << group_position
                        if mask & bit:
                            continue
                        for end, raw_features in feasible.get((group, position), ()):
                            features = tuple(raw_features[index] for index in mode)
                            for cost, path in partials:
                                next_cost = tuple(
                                    float(left + right)
                                    for left, right in zip(cost, features)
                                )
                                next_states[(mask | bit, end)].append(
                                    (next_cost, (*path, (group, position, end)))
                                )
                states = {}
                for key, values in next_states.items():
                    values.sort(key=lambda item: (item[0], item[1]))
                    states[key] = values[: self.context.config.street_solution_limit]
                if not states:
                    break
            final_key = ((1 << len(groups)) - 1, len(tokens))
            for cost, path in states.get(final_key, ()):
                trial = assignment.copy()
                for group, start, end in path:
                    rows = [row for token in tokens[start:end] for row in token]
                    trial[rows] = group
                moved_rows = tuple(
                    int(row)
                    for row in segment
                    if int(trial[row]) != int(assignment[row])
                )
                if not moved_rows:
                    continue
                state = assignment_fingerprint(trial, special_groups)
                assignments[state] = RefinementProposal(
                    proposal_id=_proposal_identifier(
                        "street_repartition", street, tuple(path), mode
                    ),
                    kind="street_repartition",
                    assignment=trial,
                    territories=tuple(groups),
                    moved_rows=tuple(sorted(moved_rows)),
                    reason=(
                        "Fusione locale della fascia stradale e nuova partizione "
                        "in intervalli civici continui"
                    ),
                    special_groups=special_groups,
                    details={
                        "street": street,
                        "fragmentations_before": fragmentation,
                        "partition": [list(item) for item in path],
                        "generator_cost": list(cost),
                    },
                )
        return sorted(
            assignments.values(),
            key=lambda proposal: (len(proposal.moved_rows), proposal.proposal_id),
        )


class _IndependentCritic:
    def review(
        self,
        before: TopologyReport,
        after: TopologyReport,
        config: RefinerConfig,
    ) -> CandidateDecision:
        return compare_error_vectors(
            before.error_vector,
            after.error_vector,
            epsilon=config.epsilon,
        )


class _RigidVerifier:
    def __init__(self, context: _Context) -> None:
        self.context = context

    def verify(
        self,
        before_assignment: np.ndarray,
        proposal: RefinementProposal,
        before_report: TopologyReport,
        after_report: TopologyReport,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        after = proposal.assignment
        if after.shape != before_assignment.shape:
            return ("copertura righe modificata",)
        if np.any(after < 0):
            reasons.append("assegnazioni mancanti")
        before_members = _members(before_assignment)
        after_members = _members(after)
        if sum(len(rows) for rows in after_members.values()) != len(after):
            reasons.append("copertura non completa")
        for group, rows in sorted(after_members.items()):
            if not rows:
                reasons.append(f"territorio {group + 1} vuoto")
                continue
            special = group in proposal.special_groups
            total = _group_total(rows, self.context.weights)
            indivisible = len(rows) == 1 and total > self.context.config.relaxed_max_families
            if not special and not indivisible and not (
                self.context.config.relaxed_min_families
                <= total
                <= self.context.config.relaxed_max_families
            ):
                reasons.append(
                    f"territorio {group + 1} fuori fascia rigida: {total} famiglie"
                )
            before_components = (
                len(before_report.territories[group].components)
                if group in before_report.territories
                else 1
            )
            after_components = len(after_report.territories[group].components)
            if not special and after_components > before_components:
                reasons.append(
                    f"territorio {group + 1} peggiora la connettività "
                    f"({before_components} -> {after_components})"
                )
            if not special and group not in before_members and after_components > 1:
                reasons.append(f"nuovo territorio {group + 1} disconnesso")
            external_ok, external_reason = _call_group_validator(
                self.context.group_validator,
                rows,
                group,
                special,
            )
            if not external_ok:
                reasons.append(
                    external_reason or f"validatore esterno rifiuta il territorio {group + 1}"
                )
        new_groups = set(after_members) - set(before_members)
        if any(group not in proposal.special_groups for group in new_groups):
            reasons.append("un nuovo territorio non è dichiarato speciale")
        for block in self.context.locked_blocks:
            if len({int(after[row]) for row in block}) > 1:
                reasons.append(f"nucleo bloccato spezzato: {list(block)}")
        changed_protected = sorted(
            row
            for row in self.context.protected_rows
            if int(after[row]) != int(before_assignment[row])
        )
        if changed_protected:
            reasons.append(f"righe protette modificate: {changed_protected}")
        if (
            after_report.error_vector.nucleus_barrier_violations
            > before_report.error_vector.nucleus_barrier_violations
        ):
            reasons.append("aumentano le violazioni di nuclei o barriere")
        return tuple(dict.fromkeys(reasons))


def _audit_entry(
    *,
    iteration: int,
    proposal: RefinementProposal,
    outcome: str,
    before_state: str,
    proposed_state: str,
    before_report: TopologyReport,
    after_report: TopologyReport | None,
    critic: CandidateDecision | None,
    verifier_reasons: Sequence[str],
    before_assignment: np.ndarray,
) -> RefinementAuditEntry:
    reason_parts = []
    if critic is not None and critic.reasons:
        reason_parts.extend(critic.reasons)
    reason_parts.extend(verifier_reasons)
    reason = "; ".join(reason_parts) if reason_parts else proposal.reason
    details = dict(proposal.details)
    details["changes"] = [
        {
            "row": int(row),
            "from": int(before_assignment[row]),
            "to": int(proposal.assignment[row]),
        }
        for row in proposal.moved_rows
        if int(before_assignment[row]) != int(proposal.assignment[row])
    ]
    return RefinementAuditEntry(
        iteration=iteration,
        proposal_id=proposal.proposal_id,
        kind=proposal.kind,
        outcome=outcome,
        reason=reason,
        territories=proposal.territories,
        moved_rows=proposal.moved_rows,
        before_state=before_state,
        proposed_state=proposed_state,
        before_vector=before_report.error_vector,
        after_vector=None if after_report is None else after_report.error_vector,
        first_changed_metric=None if critic is None else critic.first_changed_metric,
        critic_reasons=tuple() if critic is None else critic.reasons,
        verifier_reasons=tuple(verifier_reasons),
        rollback=outcome != "accepted",
        details=details,
    )


def refine_assignment(
    assignment: Sequence[int] | np.ndarray,
    graph: TopologyGraph,
    *,
    weights: Sequence[int] | np.ndarray | None = None,
    walking_distances_m: np.ndarray | None = None,
    special_groups: Iterable[int] = (),
    special_labels: Mapping[int, str] | None = None,
    locked_blocks: Iterable[Iterable[int]] | None = None,
    protected_rows: Iterable[int] | None = None,
    barrier_pairs: Iterable[tuple[int, int]] | None = None,
    config: RefinerConfig | None = None,
    group_validator: GroupValidator | None = None,
) -> RecursiveRefinementResult:
    """Rifinisce ricorsivamente l'assegnazione e conserva l'audit completo."""

    started = time.perf_counter()
    values = np.asarray(assignment, dtype=np.int64).copy()
    if values.shape != (len(graph.xy),) or np.any(values < 0):
        raise ValueError("assignment non valido o non allineato al grafo")
    family_weights = (
        np.ones(len(values), dtype=np.int64)
        if weights is None
        else np.asarray(weights, dtype=np.int64)
    )
    if family_weights.shape != values.shape or np.any(family_weights < 0):
        raise ValueError("weights non valido o non allineato")
    settings = config or RefinerConfig()
    locked = tuple(
        tuple(sorted({int(row) for row in block})) for block in (locked_blocks or ())
    )
    protected = frozenset(int(row) for row in (protected_rows or ()))
    if any(row < 0 or row >= len(values) for row in protected):
        raise ValueError("protected_rows contiene indici non validi")
    barriers = tuple(
        sorted({tuple(sorted((int(left), int(right)))) for left, right in (barrier_pairs or ())})
    )
    current_special = frozenset(int(group) for group in special_groups)
    current_labels = {int(group): str(label) for group, label in (special_labels or {}).items()}
    context = _Context(
        graph=graph,
        weights=family_weights,
        walking_distances_m=(
            None if walking_distances_m is None else np.asarray(walking_distances_m, dtype=float)
        ),
        locked_blocks=locked,
        protected_rows=protected,
        barrier_pairs=barriers,
        config=settings,
        group_validator=group_validator,
    )
    if context.walking_distances_m is not None and context.walking_distances_m.shape != (
        len(values),
        len(values),
    ):
        raise ValueError("walking_distances_m non allineata")

    def analyze(state: np.ndarray, specials: frozenset[int]) -> TopologyReport:
        return analyze_assignment(
            state,
            graph,
            weights=family_weights,
            walking_distances_m=context.walking_distances_m,
            target_families=settings.target_families,
            special_groups=specials,
            locked_blocks=locked,
            barrier_pairs=barriers,
            problem_window_max_groups=min(6, settings.problem_window_max_groups),
        )

    report = analyze(values, current_special)
    initial_report = report
    generator = _AlternativeGenerator(context)
    critic = _IndependentCritic()
    verifier = _RigidVerifier(context)
    initial_state = assignment_fingerprint(values, current_special)
    visited_order = [initial_state]
    visited = {initial_state}
    audit: list[RefinementAuditEntry] = []
    accepted = 0
    rejected = 0
    cycle_rejections = 0
    iterations = 0
    stop_reason = "limite di iterazioni"

    for iteration in range(1, settings.maximum_iterations + 1):
        iterations = iteration
        if (
            settings.time_limit_s is not None
            and time.perf_counter() - started >= settings.time_limit_s
        ):
            stop_reason = "limite di tempo"
            break
        if (
            not settings.continue_after_zero_disconnected
            and report.error_vector.disconnected_components == 0
        ):
            stop_reason = "residuo rigido sotto soglia"
            break
        before_state = assignment_fingerprint(values, current_special)
        proposals = generator.generate(
            values,
            report,
            current_special,
            current_labels,
        )
        if not proposals:
            stop_reason = "nessuna proposta generata"
            break
        viable: list[
            tuple[
                tuple[int | float, ...],
                int,
                str,
                RefinementProposal,
                TopologyReport,
                CandidateDecision,
                str,
            ]
        ] = []
        for proposal in proposals:
            proposed_state = assignment_fingerprint(
                proposal.assignment, proposal.special_groups
            )
            if proposed_state in visited:
                cycle_rejections += 1
                rejected += 1
                audit.append(
                    _audit_entry(
                        iteration=iteration,
                        proposal=proposal,
                        outcome="rejected_cycle",
                        before_state=before_state,
                        proposed_state=proposed_state,
                        before_report=report,
                        after_report=None,
                        critic=None,
                        verifier_reasons=("configurazione già visitata",),
                        before_assignment=values,
                    )
                )
                continue
            after_report = analyze(proposal.assignment, proposal.special_groups)
            review = critic.review(report, after_report, settings)
            rigid_reasons = verifier.verify(
                values,
                proposal,
                report,
                after_report,
            )
            if not review.accepted or rigid_reasons:
                rejected += 1
                audit.append(
                    _audit_entry(
                        iteration=iteration,
                        proposal=proposal,
                        outcome="rejected",
                        before_state=before_state,
                        proposed_state=proposed_state,
                        before_report=report,
                        after_report=after_report,
                        critic=review,
                        verifier_reasons=rigid_reasons,
                        before_assignment=values,
                    )
                )
                continue
            moved_family_mass = sum(
                int(family_weights[row]) for row in proposal.moved_rows
            )
            viable.append(
                (
                    after_report.error_vector.as_tuple(),
                    moved_family_mass,
                    proposal.proposal_id,
                    proposal,
                    after_report,
                    review,
                    proposed_state,
                )
            )
        if not viable:
            stop_reason = "nessuna proposta accettata"
            break
        viable.sort(key=lambda item: (item[0], item[1], item[2]))
        _, _, _, chosen, chosen_report, chosen_review, chosen_state = viable[0]
        audit.append(
            _audit_entry(
                iteration=iteration,
                proposal=chosen,
                outcome="accepted",
                before_state=before_state,
                proposed_state=chosen_state,
                before_report=report,
                after_report=chosen_report,
                critic=chosen_review,
                verifier_reasons=(),
                before_assignment=values,
            )
        )
        values = chosen.assignment.copy()
        current_special = chosen.special_groups
        current_labels = dict(chosen.special_labels or current_labels)
        report = chosen_report
        visited.add(chosen_state)
        visited_order.append(chosen_state)
        accepted += 1
    else:
        stop_reason = "limite di iterazioni"

    elapsed = time.perf_counter() - started
    return RecursiveRefinementResult(
        assignment=values,
        special_groups=current_special,
        special_labels=current_labels,
        initial_report=initial_report,
        final_report=report,
        audit=audit,
        visited_states=tuple(visited_order),
        iterations=iterations,
        accepted=accepted,
        rejected=rejected,
        cycle_rejections=cycle_rejections,
        stop_reason=stop_reason,
        elapsed_s=elapsed,
    )
