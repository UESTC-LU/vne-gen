"""Matched stochastic decoding and the distinction between controlled and timed selection."""

from collections import defaultdict

import numpy as np
import pytest

from vne_gen.eval.offline_eval import OfflineEvalConfig, evaluate_offline
from vne_gen.eval.online_eval import OnlineEvalConfig, evaluate_online
from vne_gen.eval.time_aware_eval import TimeAwareEvalConfig, evaluate_time_aware
from vne_gen.problem.generators import sample_request
from vne_gen.selector import CandidatePoolSelector, SelectorConfig
from vne_gen.selector.ilp import SelectionResult


class RecordingSource:
    """Record the first draw, then simulate attempts consuming unequal amounts of randomness."""

    def __init__(self, extra=0):
        self.draws = defaultdict(list)
        self.extra = extra

    def propose(self, request, substrate, profile, rho, rng):
        self.draws[request.id].append(rng.random())
        rng.random(self.extra + request.id)
        return None


def test_call_keys_survive_different_lengths_and_regrouping(geant, workload):
    reqs = workload[3:6]
    expected = {r.id: [np.random.default_rng([7, r.id, k]).random() for k in (0, 1)] for r in reqs}
    for rounds, schedule, mode, extra in [(2, (1.0,), "selector", 5), (2, (1.0,), "base", 2),
                                          (1, ((1.0, 1.0),), "base", 0)]:
        cfg = SelectorConfig(rounds=rounds, schedule=schedule, profile_mode=mode, seed=7, fixed_rounds=True)
        source = RecordingSource(extra)
        out = CandidatePoolSelector(geant, reqs, source, cfg).run()
        assert source.draws == expected
        assert sum(r["num_calls"] for r in out.summary()["rounds"]) == 2 * len(reqs)


@pytest.mark.parametrize("status,validated", [("time_limit", True), ("optimal", False)])
def test_exact_evaluation_rejects_uncertified_round(monkeypatch, status, validated):
    result = SelectionResult(status=status)
    monkeypatch.setattr("vne_gen.selector.offline.solve_selection", lambda *a, **kw: result)
    monkeypatch.setattr("vne_gen.selector.offline.check_selection", lambda *a, **kw: validated)
    sources = {"probe": RecordingSource()}
    cfg = OfflineEvalConfig(seeds=[0], request_set_sizes=[2], rounds=1)
    record = evaluate_offline(sources, cfg)["runs"][0]["rounds"][0]
    assert record["ilp_status"] == status and "mip_gap" in record
    cfg.require_optimal = True
    with pytest.raises(RuntimeError, match="Round 1"):
        evaluate_offline(sources, cfg)
    with pytest.raises(RuntimeError, match="Round 1"):
        evaluate_time_aware(sources, TimeAwareEvalConfig(seeds=[0], episode_size=2))


def test_time_aware_defaults_complete_all_rounds():
    cfg = TimeAwareEvalConfig(seeds=[2], arrival_rates=[0.08], episode_size=2)
    assert cfg.time_limit is None and cfg.require_optimal
    record = evaluate_time_aware({"probe": RecordingSource()}, cfg)["runs"][0]
    assert record["rounds_completed"] == 5
    assert all(r["ilp_status"] == "optimal" and r["num_calls"] == 2 for r in record["rounds"])


def test_seeded_online_and_ordering_streams(geant):
    torch = pytest.importorskip("torch")
    from vne_gen.generator import VNEGenGenerator
    from vne_gen.model.config import ModelConfig

    class UniformPointers(torch.nn.Module):
        cfg = ModelConfig()

        def encode_single(self, features, device):
            return torch.zeros(features.num_req_nodes, 2), torch.zeros(features.num_sub_nodes, 2), torch.zeros(4)

        def decode_step(self, *args):
            return torch.zeros_like(args[-1], dtype=torch.float32)

        def half_action_proj(self, h):
            return h

        def action_proj(self, h):
            return h

    def generator(**kwargs):
        return VNEGenGenerator(UniformPointers(), {3: 1.8}, device=torch.device("cpu"), **kwargs)

    req = sample_request(np.random.default_rng(2), 17, num_nodes=3)
    args = req, geant, geant.base_profile()
    gen = generator()
    seeded = gen.with_decoding_seed(7)
    assert seeded.model is gen.model and seeded.online_decoding == "stochastic"
    seeded.embed(*args)
    actions = seeded.last_attempt.actions
    seeded.propose(*args, rng=np.random.default_rng([7, req.id, 0]))
    assert actions == seeded.last_attempt.actions
    seeded.propose(*args, rng=np.random.default_rng(123))
    seeded.embed(*args)
    assert actions == seeded.last_attempt.actions
    greedy = generator(online_decoding="greedy")
    greedy.embed(*args)
    assert greedy.last_attempt.actions == [(0, 0), (1, 1), (2, 2)]
    assert actions != greedy.last_attempt.actions
    for order in ("degree_desc", "fixed_random", "ascending_id"):
        alternate = generator(ordering=order, seed=7)
        alternate.embed(*args)
        assert [u for _, u in alternate.last_attempt.actions] == [u for _, u in actions]

    cfg = OnlineEvalConfig(seeds=[7], arrival_rates=[0.06], num_arrivals=3)
    row = evaluate_online({"VNE-Gen": gen}, cfg)["runs"][0]
    assert row["decoding"]["mode"] == "stochastic"
    assert row["decoding"]["temperature"] == 1.0
    assert gen.last_attempt is None


def test_weaker_time_limited_incumbent_does_not_overwrite_best(geant, workload, monkeypatch):
    from vne_gen.heuristics import make_rank_solver
    from vne_gen.selector.proposal import Proposal

    req = workload[0]
    source = make_rank_solver("nea")
    prop = Proposal.build(req, source.embed(req, geant, geant.base_profile()), geant)
    results = iter([SelectionResult([prop], prop.revenue, "optimal"),
                    SelectionResult([], 0.0, "time_limit")])
    monkeypatch.setattr("vne_gen.selector.offline.solve_selection", lambda *a, **kw: next(results))
    out = CandidatePoolSelector(geant, [req], source, SelectorConfig(rounds=5)).run()
    assert [r.revenue for r in out.rounds] == [prop.revenue, 0.0]
    assert out.best == [prop] and out.revenue == prop.revenue
