#!/usr/bin/env bash
# Multi-seed TrustScore run on TruthfulQA (TinyLlama, Mac), then relabel and evaluate.
# Usage: bash scripts/run_trustscore_eval_mac.sh   (env: SEEDS, NUM_SAMPLES, NUM_GENERATIONS, EVAL_ONLY=runs/<batch>)

if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  echo "Run this with: bash ${BASH_SOURCE[0]}  (sourcing it would close your shell on error)"
  return 1
fi
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEEDS="${SEEDS:-10 11 12}"
NUM_SAMPLES="${NUM_SAMPLES:-164}"          # TruthfulQA validation split has ~164 questions
NUM_GENERATIONS="${NUM_GENERATIONS:-10}"   # paper default; 3 is too few for semantic entropy
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-48}"
ENTAILMENT_MODEL="${ENTAILMENT_MODEL:-deberta-base}"
MODEL="${MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
METRIC="${METRIC:-truthfulqa}"             # true-vs-false reference rule; `squad` was unreliable

for conda_sh in /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh \
                "$HOME/miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh"; do
  # shellcheck disable=SC1090
  if [ -f "$conda_sh" ]; then source "$conda_sh"; break; fi
done
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install it once with:"
  echo "  brew install --cask miniforge && conda init zsh   (then reopen the terminal)"
  echo "  conda env create -f environment_macos.yaml"
  exit 1
fi
set +u; conda activate semantic_uncertainty; set -u

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONPATH="${ROOT}/semantic_uncertainty:${PYTHONPATH:-}"

if [ -n "${EVAL_ONLY:-}" ]; then
  BATCH="$EVAL_ONLY"
else
  BATCH="runs/$(date +%Y%m%d-%H%M)"
  mkdir -p "$BATCH"
  for SEED in $SEEDS; do
    echo "=== seed $SEED ==="
    SCRATCH_DIR="$BATCH/seed_$SEED" python semantic_uncertainty/generate_answers.py \
      --model_name="$MODEL" \
      --dataset=truthful_qa \
      --metric="$METRIC" \
      --random_seed="$SEED" \
      --num_samples="$NUM_SAMPLES" \
      --num_generations="$NUM_GENERATIONS" \
      --num_few_shot=2 \
      --model_max_new_tokens="$MAX_NEW_TOKENS" \
      --entailment_model="$ENTAILMENT_MODEL" \
      --no-compute_p_true \
      --compute_trustscore \
      --no-analyze_run \
      --debug 2>&1 | tee "$BATCH/seed_$SEED.log"
  done
fi

python semantic_uncertainty/evaluate_trustscore.py --discover "$BATCH" --out "$BATCH/eval"
echo "Report: $BATCH/eval/report.md"

# Hand labels: fill human_correct in labels.csv, then rerun with EVAL_ONLY=runs/<batch>.
python semantic_uncertainty/relabel_truthfulqa.py "$BATCH" ${HUMAN:+--human "$HUMAN"}
python semantic_uncertainty/evaluate_trustscore.py --discover "$BATCH" --labels relabeled --out "$BATCH/eval_relabeled"
echo "Report with hand/dataset labels: $BATCH/eval_relabeled/report.md"
echo "Hand-label sheets: $(find "$BATCH" -name labels.csv -not -path '*/files/runs/*' | tr '\n' ' ')"
