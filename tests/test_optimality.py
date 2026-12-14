import json
from types import SimpleNamespace

import numpy as np
import pytest

from vne_gen.eval import optimality
from vne_gen.eval.instances import instance_data
from vne_gen.eval.optimality import OptimalityConfig, evaluate_optimality, full_space_optimum
from vne_gen.heuristics import make_rank_solver
from vne_gen.problem.request import Request
from vne_gen.problem.substrate import Substrate


def contested_instance():
    """Only the link is scarce. The two requests earn 4 and 5 on their own."""
    sub = Substrate.from_dict({"num_nodes": 2, "edges": [[0, 1]], "link_cap": [3],
                               "node_cap": [[5, 5, 5]] * 2})
    reqs = [Request(i, np.ones((2, 3), dtype=int), [(0, 1)], np.array([d])) for i, d in [(10, 2), (77, 3)]]
    return sub, reqs


def test_archived_competition_and_certificates(tmp_path):
    sub, reqs = contested_instance()
    path = tmp_path / "seed_2014.json"
    path.write_text(json.dumps(instance_data(2014, sub, reqs)))
    cfg = OptimalityConfig(seeds=(2014,), substrate_nodes=2, num_requests=2, instances_dir=str(tmp_path))
    result = evaluate_optimality({"nea": make_rank_solver("nea")}, cfg, str(tmp_path / "out.json"))
    ref = result["references"][0]
    assert ref["origin"] == "provided"
    assert ref["certificate"] == "milp_bound"
    assert ref["admitted"] == [77]
    assert ref["full_space_optimum"] == pytest.approx(5)
    assert ref["upper_bound"] == pytest.approx(5)
    assert result["rows"][0]["instance_sha256"] == ref["instance_sha256"]
    assert result["rows"][0]["gap_pct"] == pytest.approx(0)
    assert json.loads((tmp_path / "out.json").read_text())["references"][0]["mappings"]["77"]
    enumerated = full_space_optimum(sub, reqs, method="subsets")
    assert enumerated.revenue == pytest.approx(5)
    assert enumerated.excluded_sets == [[10, 77]]


def test_synthetic_roundtrip(tmp_path):
    cfg = OptimalityConfig(seeds=(7,), num_requests=1, export_instances=str(tmp_path))
    ref = evaluate_optimality({}, cfg)["references"][0]
    assert ref["certificate"] == "all_admitted"
    replay = OptimalityConfig(seeds=(7,), num_requests=1, instances_dir=str(tmp_path))
    loaded = evaluate_optimality({}, replay)["references"][0]
    assert ref["instance_sha256"] == loaded["instance_sha256"]
    assert ref["origin"] == loaded["origin"] == "synthetic"
    assert "Infinity" not in (tmp_path / "seed_7.json").read_text()
    with pytest.raises(FileExistsError):
        evaluate_optimality({}, cfg)


def test_missing_or_invalid_input_does_not_fall_back(tmp_path):
    cfg = OptimalityConfig(seeds=(90,), instances_dir=str(tmp_path), substrate_nodes=2, num_requests=2)
    with pytest.raises(FileNotFoundError):
        evaluate_optimality({}, cfg)
    path = tmp_path / "seed_90.json"
    data = instance_data(90, *contested_instance())
    data["requests"][0]["link_demand"][0] = 2.5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="nonnegative integers"):
        evaluate_optimality({}, cfg)


@pytest.mark.parametrize("method", ["joint", "subsets"])
@pytest.mark.parametrize("incumbent", [None, np.zeros(18)])
def test_timeout_does_not_prove_optimality_or_exclusion(monkeypatch, method, incumbent):
    res = SimpleNamespace(x=incumbent, status=1, message="time limit")
    monkeypatch.setattr(optimality, "milp", lambda *args, **kwargs: res)
    with pytest.raises(RuntimeError, match="uncertified"):
        full_space_optimum(*contested_instance(), method=method)


def test_joint_mapping_validation_includes_other_requests(monkeypatch):
    from vne_gen.problem.feasibility import ValidationError

    # A solver claiming admission of both requests uses 5 units on a link of capacity 3.
    # Columns are z, x, y in the order in _solve, with identical placements 0->0 and 1->1.
    x = np.array([1, 1] + [1, 0, 0, 1] * 2 + [1, 0] * 2)
    monkeypatch.setattr(optimality, "milp", lambda *a, **kw: SimpleNamespace(status=0, x=x))
    with pytest.raises(ValidationError, match="link capacity"):
        full_space_optimum(*contested_instance())
