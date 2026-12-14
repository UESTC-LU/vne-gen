"""Portable, ordered, static inputs for the small-instance comparison in Section VI-H."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from ..problem.request import Request
from ..problem.substrate import Substrate


def instance_data(seed: int, substrate: Substrate, requests: Sequence[Request]) -> dict:
    # Static VNE has no clock. Omitting departure also avoids non-standard JSON Infinity.
    rows = [{k: v for k, v in r.to_dict().items() if k not in ("arrival", "departure")} for r in requests]
    return {"seed": seed, "substrate": substrate.to_dict(), "requests": rows}


def fingerprint(data: dict) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def export_instance(directory: str, data: dict) -> None:
    """Export a synthetic fixture without overwriting a saved experiment."""
    path = Path(directory) / f"seed_{data['seed']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(dict(data, origin="synthetic"), f, indent=2, allow_nan=False)
        f.write("\n")


def _check_graph(graph: dict, n: int, node_key: str, link_key: str) -> None:
    for key in (node_key, link_key):
        values = np.asarray(graph[key])
        if values.size and (values.dtype.kind not in "iu" or np.any(values < 0)):
            raise ValueError(f"{key} must contain nonnegative integers")
    seen = set()
    for u, v in graph["edges"]:
        if type(u) is not int or type(v) is not int or not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError(f"invalid edge {(u, v)}")
        pair = (min(u, v), max(u, v))
        if pair in seen:
            raise ValueError(f"duplicate undirected edge {pair}")
        seen.add(pair)


def load_instance(directory: str, seed: int) -> Tuple[Substrate, List[Request], str]:
    """Load by seed, keeping the exact edge and request order. Missing inputs are fatal."""
    path = Path(directory) / f"seed_{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(data["seed"]) is not int or data["seed"] != seed:
        raise ValueError(f"seed mismatch in {path}")
    sub = data["substrate"]
    if type(sub["num_nodes"]) is not int or sub["num_nodes"] <= 0:
        raise ValueError(f"invalid substrate size in {path}")
    _check_graph(sub, sub["num_nodes"], "node_cap", "link_cap")
    requests = []
    for row in data["requests"]:
        if type(row["id"]) is not int or row["id"] < 0:
            raise ValueError(f"invalid request id in {path}")
        _check_graph(row, len(row["node_demand"]), "node_demand", "link_demand")
        requests.append(Request.from_dict(row))
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError(f"expected nonempty requests with unique ids in {path}")
    # A saved synthetic input stays synthetic on replay. Loading a file cannot establish its history.
    origin = "synthetic" if data.get("origin") == "synthetic" else "provided"
    return Substrate.from_dict(sub), requests, origin
