"""Request-level runtime and memory measurements (Sec. VI-G).

For each substrate (GEANT-40, Waxman-100, Waxman-500) and request-size bucket (2-4, 5-7, 8-10 nodes) every
method is timed on the same request instances and residual-capacity snapshots.  Latency statistics cover
instances on which every method returns a feasible mapping.  The success-conditioned sequential
rate is the inverse of the mean latency.
Checkpoint loading is excluded.  For VNE-Gen the timing covers graph-state construction, decoding, routing
and residual-resource updates but excludes cross-request candidate selection.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..env.simulator import run_online
from ..heuristics.ranking import make_rank_solver
from ..problem.feasibility import is_feasible
from ..problem.generators import generate_workload, sample_request
from ..problem.substrate import CapacityProfile, Substrate
from .online_eval import build_substrate, decoding_metadata, seeded_solver

logger = logging.getLogger(__name__)


@dataclass
class RuntimeConfig:
    substrates: Sequence[str] = ("geant", "waxman100", "waxman500")
    size_buckets: Sequence[Tuple[int, int]] = ((2, 4), (5, 7), (8, 10))
    calls_per_config: int = 100
    seed: int = 0
    warmup_arrivals: int = 200  # arrivals of a NEA-Rank warm-up run used to collect capacity snapshots
    warmup_lambda: Dict[str, float] = field(default_factory=lambda: {"geant": 0.06, "waxman100": 1.0, "waxman500": 8.0})
    max_attempts: Optional[int] = None  # per bucket, including unsuccessful calls


def _snapshots(substrate: Substrate, lam: float, num: int, seed: int) -> List[CapacityProfile]:
    """Residual capacity snapshots taken at arrivals of a warm-up run of NEA-Rank."""
    rng = np.random.default_rng(50_000 + seed)
    workload = generate_workload(rng, num, lam)
    snaps: List[CapacityProfile] = []
    run_online(substrate, workload, make_rank_solver("nea"), profile_hook=lambda req, prof: snaps.append(prof))
    return snaps or [substrate.base_profile()]


def _cuda_context(methods):
    try:
        import torch
    except ImportError:
        return None, None
    if not torch.cuda.is_available():
        return None, None
    device = next((m.device for m in methods.values() if hasattr(m, "device")), None)
    if device is not None and torch.device(device).type != "cuda":
        return None, None
    return torch.cuda, device


def measure_runtime(methods: Dict[str, object], cfg: RuntimeConfig, out_path: Optional[str] = None,
                    checkpoint_load_time_s: Optional[float] = None) -> dict:
    """Report paired successful-call latency, plus each method's success rate on all attempts."""
    if not methods or cfg.calls_per_config <= 0:
        raise ValueError("runtime measurement needs at least one method and a positive call count")
    budget = cfg.max_attempts if cfg.max_attempts is not None else 100 * cfg.calls_per_config
    if budget < cfg.calls_per_config:
        raise ValueError("max_attempts cannot be smaller than calls_per_config")
    rows: List[dict] = []
    methods = {name: seeded_solver(method, cfg.seed) for name, method in methods.items()}
    cuda, device = _cuda_context(methods)
    base_mem = {}
    if cuda is not None:
        cuda.synchronize(device)
        base_mem = {"allocated_mb": cuda.memory_allocated(device) / 2**20,
                    "reserved_mb": cuda.memory_reserved(device) / 2**20}
    for kind in cfg.substrates:
        substrate = build_substrate(kind, cfg.seed)
        snaps = _snapshots(substrate, cfg.warmup_lambda.get(kind, 0.06), cfg.warmup_arrivals, cfg.seed)
        for lo, hi in cfg.size_buckets:
            rng = np.random.default_rng(60_000 + cfg.seed + 100 * lo)
            latencies = {name: [] for name in methods}
            peaks = {name: [] for name in methods}
            successes = {name: 0 for name in methods}
            paired = []
            for i in range(budget):
                req = sample_request(rng, i, num_nodes=int(rng.integers(lo, hi + 1)))
                snapshot = int(rng.integers(len(snaps)))
                profile = snaps[snapshot]
                timings = {}
                # Keep all methods on the same attempted stream, including failures.
                for name, method in methods.items():
                    supplied = profile.copy()
                    if cuda is not None:
                        cuda.synchronize(device)
                        cuda.reset_peak_memory_stats(device)
                        start_alloc = cuda.memory_allocated(device)
                    t0 = time.perf_counter()
                    mapping = method.embed(req, substrate, supplied)
                    if cuda is not None:
                        cuda.synchronize(device)
                    dt = time.perf_counter() - t0
                    if mapping is not None and is_feasible(req, mapping, substrate, profile):
                        successes[name] += 1
                        peak = (cuda.max_memory_allocated(device) - start_alloc) / 2**20 if cuda is not None else None
                        timings[name] = (dt, peak)
                if len(timings) == len(methods):
                    paired.append([i, snapshot])
                    for name, (dt, peak) in timings.items():
                        latencies[name].append(dt)
                        if peak is not None:
                            peaks[name].append(peak)
                    if len(paired) == cfg.calls_per_config:
                        break
            else:
                raise RuntimeError(
                    f"{kind} {lo}-{hi} nodes: only {len(paired)}/{cfg.calls_per_config} paired successes "
                    f"in {budget} attempts (individual successes: {successes}). Increase --max-attempts."
                )
            attempts = i + 1
            for name in methods:
                lat = np.asarray(latencies[name])
                row = {
                    "method": name, "substrate": kind, "bucket": f"{lo}-{hi}", "successful_calls": int(lat.size),
                    "attempted_calls": attempts, "individual_successful_calls": successes[name],
                    "success_rate": successes[name] / attempts, "paired_success_rate": len(paired) / attempts,
                    "paired_request_snapshot_ids": paired,
                    "mean_latency_s": float(lat.mean()),
                    "p50_latency_s": float(np.percentile(lat, 50)),
                    "p99_latency_s": float(np.percentile(lat, 99)),
                    "sequential_rate_rps": float(1.0 / lat.mean()),
                    "peak_incremental_mb": float(np.mean(peaks[name])) if peaks[name] else None,
                }
                row.update(decoding_metadata(methods[name]))
                rows.append(row)
                logger.info("%s | %s | %s nodes | mean %.4fs p99 %.4fs (%d paired successes)", name, kind,
                            row["bucket"], row["mean_latency_s"], row["p99_latency_s"], lat.size)
    result = {"config": asdict(cfg), "post_load_gpu_memory": base_mem, "rows": rows}
    if checkpoint_load_time_s is not None:
        result["checkpoint_load_time_s"] = checkpoint_load_time_s
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1, default=float, allow_nan=False)
    return result
