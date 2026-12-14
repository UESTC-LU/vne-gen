"""Regression tests for the paired runtime protocol (Sec. VI-G)."""

import json

import pytest

from vne_gen.eval import runtime
from vne_gen.heuristics.ranking import make_rank_solver


class SometimesFails:
    def __init__(self, reject):
        self.reject = reject
        self.seen = []

    def embed(self, request, substrate, profile):
        self.seen.append((request.id, profile.node.tobytes(), profile.link.tobytes()))
        mapping = make_rank_solver("nea").embed(request, substrate, profile)
        profile.node.fill(0)  # a solver's scratch reservations cannot affect another call
        return None if request.id in self.reject else mapping


def test_runtime_uses_same_successful_pairs_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "_cuda_context", lambda _: (None, None))
    cfg = runtime.RuntimeConfig(substrates=["geant"], size_buckets=[(2, 2)], warmup_arrivals=1,
                                calls_per_config=2, max_attempts=4)
    a, b = SometimesFails({0}), SometimesFails({1})
    path = tmp_path / "runtime.json"
    runtime.measure_runtime({"a": a, "b": b}, cfg, out_path=path, checkpoint_load_time_s=1.5)
    data = json.loads(path.read_text())
    assert a.seen == b.seen and len(a.seen) == 4
    assert data["post_load_gpu_memory"] == {}
    assert data["checkpoint_load_time_s"] == 1.5
    for row in data["rows"]:
        assert row["paired_request_snapshot_ids"] == [[2, 0], [3, 0]]
        assert row["successful_calls"] == 2
        assert row["attempted_calls"] == 4
        assert row["individual_successful_calls"] == 3
        assert row["success_rate"] == 0.75
        assert row["paired_success_rate"] == 0.5
        assert row["peak_incremental_mb"] is None


def test_no_partial_runtime_sample(tmp_path):
    cfg = runtime.RuntimeConfig(substrates=["geant"], size_buckets=[(2, 2)], warmup_arrivals=1,
                                calls_per_config=1, max_attempts=2)
    path = tmp_path / "runtime.json"
    with pytest.raises(RuntimeError, match="only 0/1 paired successes"):
        runtime.measure_runtime({"a": SometimesFails({0}), "b": SometimesFails({1})}, cfg, out_path=path)
    assert not path.exists()
