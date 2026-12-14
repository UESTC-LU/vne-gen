#!/usr/bin/env bash
# Architecture and training ablations of Sec. VI-C on GEANT at lambda in {0.06, 0.08}.
# Usage: bash scripts/run_ablations.sh data/corpus_geant.pkl.gz runs/paper/vne_gen.pt [config]
set -euo pipefail
CORPUS=${1:-data/corpus_geant.pkl.gz}
FULL_CKPT=${2:-runs/paper/vne_gen.pt}
RATES="0.06,0.08"
CFG=${3:-configs/paper.yaml}
mkdir -p results/ablations

# 1) Virtual-node ordering: inference-time change on the frozen full checkpoint (no retraining)
for ORD in learned ascending_id degree_desc fixed_random; do
  python scripts/eval_online.py --checkpoint "$FULL_CKPT" --ordering "$ORD" --rates "$RATES" --baselines "" \
      --out "results/ablations/ordering_${ORD}.json"
done

# 2) Match the full model's actual update count and batch size after filtering the corpus.
train_variant() {
  local name=$1
  shift
  python scripts/train.py --config "$CFG" --corpus "$CORPUS" --out "runs/ablation_${name}" \
      --match-budget "$FULL_CKPT" --set "$@"
  python scripts/eval_online.py --checkpoint "runs/ablation_${name}/vne_gen.pt" --rates "$RATES" --baselines "" \
      --out "results/ablations/${name}.json"
}

train_variant shared_adapter model.shared_adapter=true
train_variant no_message_passing model.message_passing=false
train_variant gnn_pointer_bc model.backbone=mlp model.return_conditioning=false train.completed_only=true
train_variant no_return_conditioning model.return_conditioning=false
train_variant completed_only train.completed_only=true
echo "ablation results in results/ablations/"
