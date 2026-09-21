#!/usr/bin/env bash
# Small Mac demo: no A100, no Llama-2, no CUDA, no OpenAI.
# Uses TinyLlama (~1B) and DeBERTa-base on Apple GPU / CPU.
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
  --dataset=trivia_qa \
  --num_samples=8 \
  --num_generations=3 \
  --num_few_shot=2 \
  --p_true_num_fewshot=2 \
  --model_max_new_tokens=32 \
  --entailment_model=deberta-base \
  --debug
