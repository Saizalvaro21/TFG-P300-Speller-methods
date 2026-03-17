#!/bin/bash

set -euo pipefail

BASE_PATH="${BIGP3BCI_DATA:-./bigP3BCI-data}"   # ruta al dataset bigP3BCI (ver .env.example)
STUDIES=(R S1 S2)

for s in "${STUDIES[@]}"; do
    STUDY="Study${s}"
    ls&&
    python feature_extractor/64win_feature_extractor.py \
        --study-path "${BASE_PATH}\\${STUDY}" \
        --outdir "./inputs/${STUDY}\\64win_features" \
    && python feature_extractor/xdawn_feature_extractor.py \
        --study-path "${BASE_PATH}\\${STUDY}" \
        --outdir "./inputs/${STUDY}\\xdawn_features"
done