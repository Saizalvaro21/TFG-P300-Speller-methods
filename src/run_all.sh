#!/bin/bash
set -uo pipefail

PUSHBULLET_TOKEN="${PUSHBULLET_TOKEN:-}"   # se lee del entorno (ver .env.example); vacío = sin notificación
BASE_PATH="${BIGP3BCI_DATA:-./bigP3BCI-data}"   # ruta al dataset bigP3BCI (ver .env.example)
IN="./Data/inputs"
OUT="./Data/outputs"
STUDIES=(K A B C D E F G H I J L N O Q R S1 S2)

EXTRACTORS=(
    "eegnet_features:src/feature_extractor/eegnet_feature_extractor.py"
    "64win_features:src/feature_extractor/64win_feature_extractor.py"
    "xdawn_features:src/feature_extractor/xdawn_feature_extractor.py"
)

TOTAL_START=$(date +%s)

for s in "${STUDIES[@]}"; do
    STUDY="Study${s}"
    study_start=$(date +%s)
    study_report=""

    for entry in "${EXTRACTORS[@]}"; do
        FEAT_NAME="${entry%%:*}"
        EXTRACTOR="${entry##*:}"

        # --- Extract ---
        ext_start=$(date +%s)
        python "$EXTRACTOR" \
            --study-path "${BASE_PATH}\\${STUDY}" \
            --outdir "${IN}/${STUDY}\\${FEAT_NAME}"
        EXT_FAILS=$?
        ext_time=$(( $(date +%s) - ext_start ))

        # --- Train ---
        train_start=$(date +%s)
        python src/train_models/train_eval_models.py \
            --study-features "${IN}/${STUDY}\\${FEAT_NAME}" \
            --outdir "${OUT}/${STUDY}\\${FEAT_NAME}"
        TRAIN_FAILS=$?
        train_time=$(( $(date +%s) - train_start ))

        study_report="${study_report}${FEAT_NAME}:\\n"
        study_report="${study_report}  extract: ${ext_time}s, ${EXT_FAILS} failed\\n"
        study_report="${study_report}  train:   ${train_time}s, ${TRAIN_FAILS} failed\\n"
    done

    study_time=$(( $(date +%s) - study_start ))

    curl -s -u "$PUSHBULLET_TOKEN": \
        -X POST https://api.pushbullet.com/v2/pushes \
        -H 'Content-Type: application/json' \
        -d "{
              \"type\": \"note\",
              \"title\": \"${STUDY} terminado (${study_time}s)\",
              \"body\": \"$(echo -e "$study_report")\"
            }"
done

TOTAL_TIME=$(( $(date +%s) - TOTAL_START ))

curl -s -u "$PUSHBULLET_TOKEN": \
    -X POST https://api.pushbullet.com/v2/pushes \
    -H 'Content-Type: application/json' \
    -d "{
          \"type\": \"note\",
          \"title\": \"Pipeline completo\",
          \"body\": \"Duracion total: ${TOTAL_TIME}s en $(hostname)\"
        }"