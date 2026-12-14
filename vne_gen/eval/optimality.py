"""Small-instance optimality analysis (Sec. VI-H).

The full-space reference is a joint integer program that maximises admitted revenue over all feasible request
admissions, injective node placements and unsplittable link routes under the CPU, GPU, RAM and bandwidth
constraints of Sec. III.  For every instance the exact gap of a method with revenue ``J`` is

.. math:: \\mathrm{Gap} = \\frac{J^\\star_{full} - J}{J^\\star_{full}}\\times 100\\%.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix

from ..problem.feasibility import validate_mapping
from ..problem.generators import WorkloadConfig, generate_request_set, random_connected_substrate
from ..problem.mapping import Mapping
from ..problem.request import Request, request_revenue
from ..problem.substrate import NUM_RESOURCES, Substrate
from ..selector.offline import CandidatePoolSelector, SelectorConfig
from .instances import export_instance, fingerprint, instance_data, load_instance
from .online_eval import decoding_metadata

logger = logging.getLogger(__name__)


@dataclass
class OptimalityConfig:
    seeds: Sequence[int] = (2014, 2015, 2016, 2017, 2018, 2019, 2020)
    substrate_nodes: int = 8
    substrate_edge_prob: float = 0.45
    num_requests: int = 8
    min_nodes: int = 2
    max_nodes: int = 4
    rounds: int = 5
    schedule: Sequence = (1.0,)
    time_limit: Optional[float] = 600.0  # full-space ILP time limit
    selector_time_limit: Optional[float] = 300.0
    instances_dir: Optional[str] = None
    export_instances: Optional[str] = None
    reference_method: str = "joint"


@dataclass
class FullSpaceResult:
    revenue: float
    status: str
    admitted: List[int]
    mappings: Dict[int, Mapping]
    solve_time_s: float
    certificate: str
    upper_bound: float
    excluded_sets: List[List[int]] = field(default_factory=list)


def _instance(seed: int, cfg: OptimalityConfig) -> Tuple[Substrate, List[Request], str]:
    if cfg.instances_dir is not None:
        if cfg.export_instances is not None:
            raise ValueError("cannot export synthetic inputs while loading instances")
        substrate, requests, origin = load_instance(cfg.instances_dir, seed)
        if (substrate.num_nodes != cfg.substrate_nodes or len(requests) != cfg.num_requests
                or any(not cfg.min_nodes <= r.num_nodes <= cfg.max_nodes for r in requests)):
            raise ValueError(f"seed {seed}: instance dimensions disagree with evaluation settings")
        return substrate, requests, origin
    if cfg.substrate_nodes < 2 or not 0 < cfg.substrate_edge_prob <= 1 or cfg.num_requests < 1:
        raise ValueError("synthetic inputs require at least two nodes, a positive edge probability and requests")
    rng = np.random.default_rng(seed)
    substrate = random_connected_substrate(cfg.substrate_nodes, cfg.substrate_edge_prob, rng, name=f"ER-{cfg.substrate_nodes}")
    wcfg = WorkloadConfig(min_nodes=cfg.min_nodes, max_nodes=cfg.max_nodes)
    requests = generate_request_set(rng, cfg.num_requests, wcfg)
    if cfg.export_instances is not None:
        export_instance(cfg.export_instances, instance_data(seed, substrate, requests))
    return substrate, requests, "synthetic"


def instance_for(seed: int, cfg: OptimalityConfig) -> Tuple[Substrate, List[Request]]:
    substrate, requests, _ = _instance(seed, cfg)
    return substrate, requests


def full_space_optimum(
    substrate: Substrate, requests: Sequence[Request], time_limit: Optional[float] = 600.0,
    *, method: str = "joint",
) -> FullSpaceResult:
    """Certify the global objective by a matching bound or descending admission-set checks."""
    if method == "joint":
        result = _solve(substrate, requests, time_limit, fixed=False)
        if result is None:
            raise RuntimeError("joint problem is infeasible even with empty admission")
        return result
    if method != "subsets" or len(requests) > 12:
        raise ValueError("reference_method must be joint or subsets (exhaustive, at most 12 requests)")

    start = time.monotonic()
    excluded = []
    subsets = [group for k in range(len(requests), 0, -1) for group in combinations(requests, k)]

    # Integer numerator of Eq. (1) to order all subsets before any feasibility calls.
    def objective(group):
        return sum(int(r.node_demand.sum()) + NUM_RESOURCES * int(r.link_demand.sum()) for r in group)

    for group in sorted(subsets, key=objective, reverse=True):
        remaining = None if time_limit is None else time_limit - (time.monotonic() - start)
        if remaining is not None and remaining <= 0:
            raise RuntimeError("admission-set enumeration timed out before proving optimality")
        candidate = _solve(substrate, group, remaining, fixed=True)
        if candidate is not None:
            candidate.certificate = "fixed_admission"
            candidate.excluded_sets = excluded
            candidate.solve_time_s = time.monotonic() - start
            return candidate
        excluded.append([r.id for r in group])
    return FullSpaceResult(0.0, "optimal", [], {}, time.monotonic() - start, "fixed_admission", 0.0, excluded)


def _solve(
    substrate: Substrate, requests: Sequence[Request], time_limit: Optional[float], *, fixed: bool,
) -> Optional[FullSpaceResult]:
    """Solve problem (3), optionally fixing every listed request to admitted. None proves infeasibility."""
    t0 = time.monotonic()
    n, m = substrate.num_nodes, substrate.num_links
    arcs = []  # arc index -> (tail, head, edge id)
    for e, (u, v) in enumerate(substrate.edges):
        arcs.append((u, v, e))
        arcs.append((v, u, e))
    A = len(arcs)
    out_arcs = [[] for _ in range(n)]
    in_arcs = [[] for _ in range(n)]
    for a, (u, v, _) in enumerate(arcs):
        out_arcs[u].append(a)
        in_arcs[v].append(a)
    # ---- variable layout
    z_idx = {}
    x_idx = {}
    y_idx = {}
    nvar = 0
    for r, req in enumerate(requests):
        z_idx[r] = nvar
        nvar += 1
    for r, req in enumerate(requests):
        for i in range(req.num_nodes):
            for u in range(n):
                x_idx[(r, i, u)] = nvar
                nvar += 1
    for r, req in enumerate(requests):
        for l in range(req.num_links):
            for a in range(A):
                y_idx[(r, l, a)] = nvar
                nvar += 1
    c = np.zeros(nvar)
    for r, req in enumerate(requests):
        c[z_idx[r]] = -request_revenue(req)
    rows, cols, vals, lbs, ubs = [], [], [], [], []
    row = 0

    def add_row(entries, lb, ub):
        nonlocal row
        for j, v in entries:
            rows.append(row)
            cols.append(j)
            vals.append(float(v))
        lbs.append(lb)
        ubs.append(ub)
        row += 1

    for r, req in enumerate(requests):
        # each virtual node placed exactly once iff admitted
        for i in range(req.num_nodes):
            add_row([(x_idx[(r, i, u)], 1.0) for u in range(n)] + [(z_idx[r], -1.0)], 0.0, 0.0)
        # injectivity within the request
        for u in range(n):
            add_row([(x_idx[(r, i, u)], 1.0) for i in range(req.num_nodes)] + [(z_idx[r], -1.0)], -np.inf, 0.0)
        # flow conservation for every virtual link and substrate node
        for l, (i, j) in enumerate(req.edges):
            for u in range(n):
                entries = [(y_idx[(r, l, a)], 1.0) for a in out_arcs[u]] + [(y_idx[(r, l, a)], -1.0) for a in in_arcs[u]]
                entries += [(x_idx[(r, i, u)], -1.0), (x_idx[(r, j, u)], 1.0)]
                add_row(entries, 0.0, 0.0)
            # a link uses at most one outgoing arc per node (simple paths) and only when admitted
            for u in range(n):
                add_row([(y_idx[(r, l, a)], 1.0) for a in out_arcs[u]] + [(z_idx[r], -1.0)], -np.inf, 0.0)
    # node capacities
    for u in range(n):
        for q in range(NUM_RESOURCES):
            entries = [(x_idx[(r, i, u)], float(req.node_demand[i, q])) for r, req in enumerate(requests) for i in range(req.num_nodes)]
            add_row(entries, -np.inf, float(substrate.node_cap[u, q]))
    # link capacities
    for e in range(m):
        entries = []
        for r, req in enumerate(requests):
            for l in range(req.num_links):
                d = float(req.link_demand[l])
                entries.append((y_idx[(r, l, 2 * e)], d))
                entries.append((y_idx[(r, l, 2 * e + 1)], d))
        add_row(entries, -np.inf, float(substrate.link_cap[e]))
    Acon = csr_matrix(coo_matrix((vals, (rows, cols)), shape=(row, nvar)))
    options = {"disp": False, "mip_rel_gap": 0.0}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    lower = np.zeros(nvar)
    if fixed:
        lower[list(z_idx.values())] = 1
    res = milp(c, constraints=[LinearConstraint(Acon, np.asarray(lbs), np.asarray(ubs))], integrality=np.ones(nvar),
               bounds=Bounds(lower, 1), options=options)
    if res.status == 2:
        return None
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"uncertified full-space reference (HiGHS status {res.status}): {res.message}")
    x = np.asarray(res.x)
    admitted = [r for r in range(len(requests)) if x[z_idx[r]] > 0.5]
    if fixed and len(admitted) != len(requests):
        raise RuntimeError("fixed-admission solve dropped requests")
    mappings: Dict[int, Mapping] = {}
    residual = substrate.base_profile()
    for r in admitted:
        req = requests[r]
        node_map = [int(np.argmax([x[x_idx[(r, i, u)]] for u in range(n)])) for i in range(req.num_nodes)]
        paths = {}
        for l, (i, j) in enumerate(req.edges):
            nxt = {}
            for a, (u, v, _) in enumerate(arcs):
                if x[y_idx[(r, l, a)]] > 0.5:
                    nxt[u] = v
            path = [node_map[i]]
            seen = {node_map[i]}
            while path[-1] != node_map[j]:
                v = nxt[path[-1]]
                if v in seen:  # should not happen with the simple-path constraints
                    break
                seen.add(v)
                path.append(v)
            paths[l] = path
        mapping = Mapping(node_map=node_map, link_paths=paths)
        # Validate the entire admission set, including contention between distinct requests.
        validate_mapping(req, mapping, substrate, residual)
        allocation = mapping.allocation(req, substrate)
        residual = residual.subtract(allocation.node, allocation.link)
        mappings[req.id] = mapping
    revenue = float(sum(request_revenue(requests[r]) for r in admitted))
    if len(admitted) == len(requests):
        upper = sum(request_revenue(r) for r in requests)
        proof = "all_admitted"
    else:
        bound = getattr(res, "mip_dual_bound", None)
        if bound is None or not np.isfinite(bound) or abs(revenue + bound) > 1e-6:
            raise RuntimeError("full-space witness and solver bound do not match")
        upper = -float(bound)  # minimization of negative revenue
        proof = "milp_bound"
    return FullSpaceResult(revenue, "optimal", [requests[r].id for r in admitted], mappings,
                           time.monotonic() - t0, proof, upper)


def evaluate_optimality(sources: Dict[str, object], cfg: OptimalityConfig, out_path: Optional[str] = None) -> dict:
    """Compare every proposal source (through the offline selector) with the full-space optimum."""
    if len(cfg.seeds) == 0 or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("specify distinct evaluation seeds")
    rows: List[dict] = []
    references = []
    for seed in cfg.seeds:
        substrate, requests, origin = _instance(seed, cfg)
        digest = fingerprint(instance_data(seed, substrate, requests))
        ref = full_space_optimum(substrate, requests, cfg.time_limit, method=cfg.reference_method)
        references.append({
            "seed": seed, "origin": origin, "instance_sha256": digest,
            "status": ref.status, "certificate": ref.certificate, "upper_bound": ref.upper_bound,
            "full_space_optimum": ref.revenue, "solve_time_s": ref.solve_time_s,
            "admitted": ref.admitted, "excluded_sets": ref.excluded_sets,
            "mappings": {k: m.to_dict() for k, m in ref.mappings.items()},
        })
        logger.info("seed %d | %s | full-space optimum %.3f (%s, %.1fs)",
                    seed, origin, ref.revenue, ref.certificate, ref.solve_time_s)
        for name, source in sources.items():
            scfg = SelectorConfig(setting="off", rounds=cfg.rounds, schedule=cfg.schedule, fixed_rounds=False,
                                  time_limit=cfg.selector_time_limit, seed=seed)
            out = CandidatePoolSelector(substrate, requests, source, scfg).run()
            if out.revenue > ref.revenue + 1e-6:
                raise RuntimeError(f"seed {seed}: {name} exceeds the certified optimum")
            if ref.revenue <= 0:
                raise ValueError(f"seed {seed}: Eq. (13) is undefined for a zero optimum")
            gap = 100.0 * max(0.0, ref.revenue - out.revenue) / ref.revenue
            rows.append({"seed": seed, "source": name, "revenue": out.revenue, "full_space_optimum": ref.revenue,
                         "reference_status": ref.status, "gap_pct": gap, "instance_sha256": digest,
                         "rounds_completed": len(out.rounds), "selector_status": [r.ilp_status for r in out.rounds],
                         "mappings": {p.request_id: p.mapping.to_dict() for p in out.best},
                         **decoding_metadata(source, joint=True)})
            logger.info("  %s | revenue %.3f | gap %.3f%%", name, out.revenue, gap)
    summary = {}
    for name in sources:
        rs = [r for r in rows if r["source"] == name]
        tot = sum(r["revenue"] for r in rs)
        tot_ref = sum(r["full_space_optimum"] for r in rs)
        summary[name] = {
            "mean_revenue": float(np.mean([r["revenue"] for r in rs])),
            "mean_optimum": float(np.mean([r["full_space_optimum"] for r in rs])),
            "mean_gap_pct": float(np.mean([r["gap_pct"] for r in rs])),
            "max_gap_pct": float(np.max([r["gap_pct"] for r in rs])),
            "num_optimal": int(sum(1 for r in rs if r["gap_pct"] <= 1e-9)),
            "aggregate_gap_pct": 100.0 * (tot_ref - tot) / tot_ref if tot_ref > 0 else 0.0,
        }
    result = {"config": asdict(cfg), "references": references, "rows": rows, "summary": summary}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1, allow_nan=False)
    return result
