#!/bin/bash
# Jenkins "Execute shell" build step: retrain on Kaggle, gate, redeploy.
# Needs (Jenkins credentials binding): KAGGLE_JSON (secret file),
#                                     DH_USER / DH_TOKEN (Docker Hub).
set -euo pipefail

KUSER=ayesha519                                  # Kaggle username
KERNEL=$KUSER/fa23-bcs-023-train
BATCH_DS=$KUSER/fa23-bcs-023-batches
CKPT_DS=$KUSER/fa23-bcs-023-checkpoint
IMAGE=ayeshacheemaaa/fa23-bcs-023-food101
APP_URL=http://localhost                          # app runs on this VM, port 80
CONTAINER=food101

export KAGGLE_CONFIG_DIR="$WORKSPACE/.kaggle"
mkdir -p "$KAGGLE_CONFIG_DIR"
cp "$KAGGLE_JSON" "$KAGGLE_CONFIG_DIR/kaggle.json"; chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"

wait_dataset () {      # $1 = dataset id
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 || true); echo "dataset $1 status: $s"
    echo "$s" | grep -qi ready && return 0; sleep 10
  done
  echo "dataset $1 not ready after 10 min"; exit 1
}

# ---- (1) find the batch file added/changed by the latest commit ----
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '\.csv$' | head -n 1 || true)
if [ -z "$BATCH" ] || [ ! -f "$BATCH" ]; then
  echo "No new data batch in the latest commit, nothing to do."; exit 0
fi
echo "New batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"

rm -rf "$WORKSPACE/_batch" && mkdir -p "$WORKSPACE/_batch"
cp "$BATCH" "$WORKSPACE/_batch/"
cat > "$WORKSPACE/_batch/dataset-metadata.json" << META
{"title": "fa23-bcs-023-batches", "id": "$BATCH_DS", "licenses": [{"name": "CC0-1.0"}]}
META
kaggle datasets version -p "$WORKSPACE/_batch" -m "build-$BUILD_NUMBER: $(basename "$BATCH")"
sleep 15; wait_dataset "$BATCH_DS"

# ---- (2) start retraining on Kaggle (T4 x2) ----
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# ---- (3) poll until finished (40 min timeout) ----
START=$(date +%s); STARTED=0
while true; do
  s=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "[$(( ($(date +%s) - START) / 60 )) min] $s"
  if echo "$s" | grep -qiE 'running|queued'; then STARTED=1; fi
  if [ $STARTED = 1 ] && echo "$s" | grep -qi 'complete'; then break; fi
  if echo "$s" | grep -qiE 'error|cancel'; then
    echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$WORKSPACE/_failed" || true; exit 1
  fi
  if [ $(( $(date +%s) - START )) -gt 2400 ]; then echo "Timeout: Kaggle run took > 40 min"; exit 1; fi
  sleep 30
done

# ---- (4) download model.pt + metrics.json ----
rm -rf "$WORKSPACE/_out" && mkdir -p "$WORKSPACE/_out"
kaggle kernels output "$KERNEL" -p "$WORKSPACE/_out"
grep -E "GPU count|METRICS" "$WORKSPACE/_out/"*.log 2>/dev/null | tail -n 3 || true
NEW=$(jq -r '.accuracy' "$WORKSPACE/_out/metrics.json")

# ---- gate ----
OLD=$(curl -s --max-time 10 "$APP_URL/accuracy" | jq -r '.accuracy' 2>/dev/null || true)
if [ -z "$OLD" ] || [ "$OLD" = "null" ]; then OLD=0; fi
echo "New accuracy: $NEW   Running app accuracy: $OLD"

if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  jq --arg v "build-$BUILD_NUMBER" '.model_version = $v' "$WORKSPACE/_out/metrics.json" > metrics.json
  cp "$WORKSPACE/_out/model.pt" model.pt
  cat metrics.json

  # new checkpoint version on Kaggle
  rm -rf "$WORKSPACE/_ckpt" && mkdir -p "$WORKSPACE/_ckpt"
  cp model.pt metrics.json "$WORKSPACE/_ckpt/"
  cat > "$WORKSPACE/_ckpt/dataset-metadata.json" << META
{"title": "fa23-bcs-023-checkpoint", "id": "$CKPT_DS", "licenses": [{"name": "CC0-1.0"}]}
META
  kaggle datasets version -p "$WORKSPACE/_ckpt" -m "build-$BUILD_NUMBER"

  # build + push image
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DH_TOKEN" | docker login -u "$DH_USER" --password-stdin
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"

  # replace the running container
  docker rm -f "$CONTAINER" || true
  docker run -d --name "$CONTAINER" --restart always -p 80:8000 "$IMAGE:latest"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 3; done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
