#!/bin/bash

set -euo pipefail

BASE_PATH="./inputs/"

STUDIES=(S2) 

for s in "${STUDIES[@]}"; do
    STUDY="Study${s}"
    python train_models/train_eval_models.py \
        --study-features "${BASE_PATH}\\${STUDY}\\64win_features" \
        --outdir "./outputs/${STUDY}\\64win_features" \
    && python train_models/train_eval_models.py \
        --study-features "${BASE_PATH}\\${STUDY}"\\xdawn_features \
        --outdir "./outputs/${STUDY}\\xdawn_features"
done

curl -s -u "$PUSHBULLET_TOKEN": \
     -X POST https://api.pushbullet.com/v2/pushes \
     -H 'Content-Type: application/json' \
     -d "{
           \"type\": \"note\",
           \"title\": \"Training terminado\",
           \"body\": \"Finalizado en $(hostname)\"
         }"

sudo shutdown -h now 