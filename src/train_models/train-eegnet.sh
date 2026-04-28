PUSHBULLET_TOKEN="${PUSHBULLET_TOKEN:-}"   # se lee del entorno (ver .env.example); vacío = sin notificación

#!/bin/bash

set -euo pipefail

BASE_PATH="${BIGP3BCI_DATA:-./bigP3BCI-data}"   # ruta al dataset bigP3BCI (ver .env.example)

IN="./inputs/"

STUDIES=(A B C D E F G H I J K L N O Q R S1 S2) 

for s in "${STUDIES[@]}"; do

    start_time=$(date +%s)
    STUDY="Study${s}"
    python feature_extractor/eegnet_feature_extractor.py \
        --study-path "${BASE_PATH}\\${STUDY}" \
        --outdir "./inputs/${STUDY}\\eegnet_features" \

    python train_models/train_eval_models.py \
        --study-features "${IN}\\${STUDY}\\eegnet_features" \
        --outdir "./outputs/${STUDY}\\eegnet_features" \

    end_time=$(date +%s)
    TIME=$((end_time - start_time))
    
    curl -s -u "$PUSHBULLET_TOKEN": \
     -X POST https://api.pushbullet.com/v2/pushes \
     -H 'Content-Type: application/json' \
     -d "{
           \"type\": \"note\",
           \"title\": \"${STUDY} ha terminado\",
           \"body\": \"Duracion: ${TIME}\"
         }"
    
done

curl -s -u "$PUSHBULLET_TOKEN": \
     -X POST https://api.pushbullet.com/v2/pushes \
     -H 'Content-Type: application/json' \
     -d "{
           \"type\": \"note\",
           \"title\": \"Training terminado\",
           \"body\": \"Finalizado en $(hostname)\"
         }"




