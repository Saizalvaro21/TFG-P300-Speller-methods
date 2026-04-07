#!/bin/bash
# Run the full EEGNet fine-tuning pipeline locally (no SGE).
# Four steps: preprocess -> global fine-tune -> per-subject fine-tune + features -> train classifiers
#
# Usage: bash run_finetune_local.sh [STUDY1 STUDY2 ...]
#   e.g.: bash run_finetune_local.sh K A B
#   If no studies specified, processes all 18.

set -eo pipefail

# ── Pushbullet notifications ──
PUSHBULLET_TOKEN="${PUSHBULLET_TOKEN:-}"   # se lee del entorno (ver .env.example); vacío = sin notificación

notify() {
    local title="$1"
    local body="$2"
    curl -s -u "$PUSHBULLET_TOKEN": \
        -X POST https://api.pushbullet.com/v2/pushes \
        -H 'Content-Type: application/json' \
        -d "{
              \"type\": \"note\",
              \"title\": \"$title\",
              \"body\": \"$body\"
            }" > /dev/null 2>&1 || true
}

on_error() {
    local step="$1"
    notify "FAILED: $step" "Step failed on $(hostname) at $(date)"
    exit 1
}

# ── Activate project venv ──
VENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.venv"
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
fi

# ── Editable paths ──
BASE_PATH="${BIGP3BCI_DATA:-./bigP3BCI-data}"   # ruta al dataset bigP3BCI (ver .env.example)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

CACHE_DIR="$PROJECT_DIR/Data/Preprocessed"
CONFIG="$SCRIPT_DIR/configs/finetune_local_config.json"
GLOBAL_MODEL="$BASE_PATH/models/eegnet_global_local.pt"
IN="$PROJECT_DIR/Data/inputs"
OUT="$PROJECT_DIR/Data/outputs"
FEAT_NAME="P3Eegnet_features"

# Study list (same order as run_all.sh)
ALL_STUDIES=(K A B C D E F G H I J L N O Q R S1 S2)

if [ $# -gt 0 ]; then
    STUDIES=("$@")
else
    STUDIES=("${ALL_STUDIES[@]}")
fi

# Build full study names for the Python scripts
# Uppercase for raw data paths (BASE_PATH), lowercase for project paths (IN/OUT)
STUDIES_FULL=()
STUDIES_LOWER=()
for s in "${STUDIES[@]}"; do
    STUDIES_FULL+=("Study${s}")
    STUDIES_LOWER+=("study${s}")
done

cd "$SCRIPT_DIR"

TOTAL_START=$(date +%s)

echo "============================================================"
echo "Step 1/4: Preprocessing epochs"
echo "============================================================"
step_start=$(date +%s)
python3 preprocess_epochs.py \
    --data-base-path "$BASE_PATH" \
    --cache-dir "$CACHE_DIR" \
    --studies "${STUDIES_FULL[@]}" || on_error "Step 1/4: Preprocessing epochs"
step_time=$(( $(date +%s) - step_start ))
notify "Step 1/4 done (${step_time}s)" "Preprocessing epochs finished on $(hostname)"

echo ""
echo "============================================================"
echo "Step 2/4: Global fine-tuning"
echo "============================================================"
step_start=$(date +%s)
python3 eegnet_finetune_global_local.py \
    --cache-dir "$CACHE_DIR" \
    --output-model "$GLOBAL_MODEL" \
    --config "$CONFIG" \
    --studies "${STUDIES_FULL[@]}" || on_error "Step 2/4: Global fine-tuning"
step_time=$(( $(date +%s) - step_start ))
notify "Step 2/4 done (${step_time}s)" "Global fine-tuning finished on $(hostname)"

echo ""
echo "============================================================"
echo "Step 3/4: Per-subject fine-tuning + feature extraction"
echo "============================================================"
step_start=$(date +%s)
python3 eegnet_finetune_subject_local.py \
    --data-base-path "$BASE_PATH" \
    --cache-dir "$CACHE_DIR" \
    --output-base "$IN" \
    --config "$CONFIG" \
    --base-model "$GLOBAL_MODEL" \
    --studies "${STUDIES_FULL[@]}" || on_error "Step 3/4: Per-subject fine-tuning"
step_time=$(( $(date +%s) - step_start ))
notify "Step 3/4 done (${step_time}s)" "Per-subject fine-tuning + feature extraction finished on $(hostname)"

echo ""
echo "============================================================"
echo "Step 4/4: Training classifiers"
echo "============================================================"
step_start=$(date +%s)
for s in "${STUDIES[@]}"; do
    STUDY_NAME="Study${s}"
    echo "  Training classifiers for ${STUDY_NAME}..."
    python3 "$PROJECT_DIR/src/train_models/train_eval_models.py" \
        --study-features "${IN}/study${s}/${FEAT_NAME}" \
        --outdir "${OUT}/${STUDY_NAME}/${FEAT_NAME}" || on_error "Step 4/4: Training classifiers (${STUDY_NAME})"
done
step_time=$(( $(date +%s) - step_start ))
notify "Step 4/4 done (${step_time}s)" "Training classifiers finished on $(hostname)"

TOTAL_TIME=$(( $(date +%s) - TOTAL_START ))

echo ""
echo "============================================================"
echo "Pipeline complete!"
echo "============================================================"
notify "Pipeline complete (${TOTAL_TIME}s)" "Full finetune pipeline finished on $(hostname) in ${TOTAL_TIME}s"
