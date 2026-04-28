#!/bin/bash

set -euo pipefail

PUSHBULLET_TOKEN="${PUSHBULLET_TOKEN:-}"   # se lee del entorno (ver .env.example); vacío = sin notificación

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Activate project venv
VENV_DIR="$PROJECT_DIR/.venv"
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
fi

BASE_PATH="${BIGP3BCI_DATA:-./bigP3BCI-data}"   # ruta al dataset bigP3BCI (ver .env.example)
MODEL_DIR="$BASE_PATH/models"
CACHE_DIR="$PROJECT_DIR/Data/Preprocessed"
IN="$PROJECT_DIR/Data/inputs"
OUT="$PROJECT_DIR/Data/outputs"

STUDIES=(A B C D E F G H I J K L N O Q R S1 S2)

for s in "${STUDIES[@]}"; do

    start_time=$(date +%s)
    STUDY_IN="study${s}"
    STUDY_OUT="Study${s}"

    # 1) Extract global-finetuned features (uses cache → minutes, not hours)
    python3 "$PROJECT_DIR/src/feature_extractor/eegnet_feature_extractor.py" \
        --study-path "Study${s}" \
        --outdir "${IN}/${STUDY_IN}/P3Eegnet_features" \
        --finetuned-model-dir "$MODEL_DIR" \
        --cache-dir "$CACHE_DIR"

    # 2) Train classifiers on global-finetuned features
    #    --mode no_svc: drops SVC (O(n³) on 13k samples), keeps LR/KNN/DT/LDA
    python3 "$PROJECT_DIR/src/train_models/train_eval_models.py" \
        --study-features "${IN}/${STUDY_IN}/P3Eegnet_features" \
        --outdir "${OUT}/${STUDY_OUT}/P3Eegnet_features" \
        --mode no_svc --cv 3

    # 3) Train classifiers on per-subject finetuned features
    python3 "$PROJECT_DIR/src/train_models/train_eval_models.py" \
        --study-features "${IN}/${STUDY_IN}/eegnet_finetuned_features" \
        --outdir "${OUT}/${STUDY_OUT}/eegnet_finetuned_features" \
        --mode no_svc --cv 3

    end_time=$(date +%s)
    TIME=$((end_time - start_time))

    curl -s -u "$PUSHBULLET_TOKEN": \
     -X POST https://api.pushbullet.com/v2/pushes \
     -H 'Content-Type: application/json' \
     -d "{
           \"type\": \"note\",
           \"title\": \"${STUDY} ha terminado\",
           \"body\": \"Duracion: ${TIME}s\"
         }" > /dev/null 2>&1 || true

done

curl -s -u "$PUSHBULLET_TOKEN": \
     -X POST https://api.pushbullet.com/v2/pushes \
     -H 'Content-Type: application/json' \
     -d "{
           \"type\": \"note\",
           \"title\": \"Training terminado\",
           \"body\": \"Finalizado en $(hostname)\"
         }" > /dev/null 2>&1 || true
