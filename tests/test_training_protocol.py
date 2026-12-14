"""Regression tests for Sec. VI-C and training provenance."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from vne_gen.data.collect import collect_corpus  # noqa: E402
from vne_gen.data.dataset import TrajectoryDataset, collate_examples  # noqa: E402
from vne_gen.data.features import FeatureConfig  # noqa: E402
from vne_gen.model.backbone import CausalBackbone  # noqa: E402
from vne_gen.model.config import ModelConfig  # noqa: E402
from vne_gen.model.vne_gen import VNEGenModel, batch_to_tensors  # noqa: E402
from vne_gen.train.trainer import Trainer, TrainConfig, match_training_budget  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash driver")
def test_driver_supplies_paper_ablations(tmp_path):
    # Intercept the Python commands to exercise the shell's argument expansion.
    result = subprocess.run(
        ["bash", "-c", 'python() { echo "$*"; }; source "$1" corpus.gz full.pt',
         "test", str(ROOT / "scripts" / "run_ablations.sh")],
        cwd=tmp_path, check=True, text=True, capture_output=True,
    )
    trains = [line for line in result.stdout.splitlines() if line.startswith("scripts/train.py ")]
    assert len(trains) == 5
    assert all("--match-budget full.pt" in line for line in trains)
    bc = next(line for line in trains if "ablation_gnn_pointer_bc" in line)
    assert {"model.backbone=mlp", "model.return_conditioning=false", "train.completed_only=true"} <= set(bc.split())


def test_filtered_budget_and_parameter_summary(geant, tmp_path):
    ref = tmp_path / "full.pt"
    torch.save({"train_config": {"batch_size": 2}}, ref)
    cfg = TrainConfig(completed_only=True, epochs=1, num_workers=0)
    with pytest.raises(ValueError, match="extra.step"):
        match_training_budget(cfg, str(ref))

    records, _ = collect_corpus(geant, total_attempts=100, seed=11, arrivals_per_episode=100)
    success = next(r for r in records if r.success)
    failure = next(r for r in records if not r.success)
    ds = TrajectoryDataset(geant, [success, failure], completed_only=True)
    assert ds.records == [success]
    torch.save({"train_config": {"batch_size": len(ds)}, "extra": {"step": 2}}, ref)
    match_training_budget(cfg, str(ref))
    model = VNEGenModel(ModelConfig(backbone="mlp", gnn_hidden=8, d_model=16, pointer_dim=8,
                                   return_conditioning=False, dropout=0.0))
    trainer = Trainer(model, cfg, device=torch.device("cpu"), out_dir=str(tmp_path))
    # There is only one batch per epoch. Matching updates requires a second pass.
    trainer.fit(ds, {success.request.num_nodes: success.initial_return}, FeatureConfig())
    summary = json.loads((tmp_path / "training_summary.json").read_text())
    assert summary["optimizer_steps"] == 2
    assert summary["batch_size"] == len(ds)
    assert summary["completed_attempts"] == summary["train_attempts"] == 1
    for name in ("total", "trainable"):
        counts = summary["parameters"]
        assert sum(group[name] for group in counts["by_module"].values()) == counts[name]

    model.eval()
    batch = batch_to_tensors(collate_examples([ds[0]], 3), trainer.device)
    original = model(batch)
    batch["win_rtg"] += 100.0
    changed = model(batch)
    for key in ("logits_V", "logits_S"):
        torch.testing.assert_close(original[key], changed[key])
    with pytest.raises(ValueError, match="full batch"):
        trainer.fit(TrajectoryDataset(geant, [failure], completed_only=True), {}, FeatureConfig())


def test_missing_pretrained_model_fails(monkeypatch):
    transformers = pytest.importorskip("transformers")

    def unavailable(*args, **kwargs):
        raise OSError("pretrained weights missing")

    monkeypatch.setattr(transformers.GPT2Model, "from_pretrained", unavailable)
    with pytest.raises(OSError, match="pretrained weights missing"):
        CausalBackbone(ModelConfig(pretrained="unavailable"))


def test_paper_objective_averages_summed_losses_over_all_attempts(geant, workload):
    from vne_gen.env.mapping_env import MappingAttempt
    from vne_gen.heuristics import make_rank_solver

    req = workload[0]
    good = make_rank_solver("nea").run_attempt(req, geant, geant.base_profile()).record()
    empty = geant.base_profile()
    empty.node[:] = 0
    failed = MappingAttempt(geant, req, empty)
    failed.terminate_empty()
    dataset = TrajectoryDataset(geant, [good, failed.record()])
    assert dataset.steps_per_attempt == req.num_nodes / 2
    model = VNEGenModel(ModelConfig(backbone="mlp", gnn_hidden=8, d_model=16, pointer_dim=8))
    batch = batch_to_tensors(collate_examples([dataset[k] for k in range(len(dataset))], 3), torch.device("cpu"))
    output = model(batch)
    with torch.no_grad():
        model.log_sigma_V.fill_(0.25)
    losses = model.losses(output, batch, steps_per_attempt=dataset.steps_per_attempt)
    for stage, target in (("V", "v"), ("S", "u")):
        summed = torch.nn.functional.cross_entropy(output["logits_" + stage], batch["target_" + target], reduction="sum")
        torch.testing.assert_close(losses["L_" + stage], summed / 2)
    expected = losses["L_V"] / (2 * torch.exp(2 * model.log_sigma_V)) + losses["L_S"] / 2 + 0.25
    torch.testing.assert_close(losses["loss"], expected)
