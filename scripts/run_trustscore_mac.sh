#!/usr/bin/env bash
# TrustScore Mac experiment: Semantic Entropy vs SE + token confidence.
# TruthfulQA subset, TinyLlama, offline wandb. No Llama-2 / A100 / OpenAI.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh
fi
conda activate semantic_uncertainty

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONPATH="${ROOT}/semantic_uncertainty:${PYTHONPATH:-}"

python semantic_uncertainty/generate_answers.py \
  --model_name=TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dataset=truthful_qa \
  --metric=truthfulqa \
  --num_samples=60 \
  --num_generations=3 \
  --num_few_shot=2 \
  --model_max_new_tokens=48 \
  --entailment_model=deberta-base \
  --no-compute_p_true \
  --compute_trustscore \
  --no-analyze_run \
  --debug
