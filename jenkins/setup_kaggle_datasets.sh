#!/bin/bash
# ONE-TIME setup on the VM: creates the two private Kaggle datasets
#   <user>/fa23-bcs-023-checkpoint  (model.pt + metrics.json of the served model)
#   <user>/fa23-bcs-023-batches     (data batches pushed by Jenkins)
# Usage: bash jenkins/setup_kaggle_datasets.sh <kaggle_username> <dir with model.pt + metrics.json>
set -euo pipefail
KUSER=$1; SRC=$2

rm -rf /tmp/ckpt /tmp/batchds && mkdir -p /tmp/ckpt /tmp/batchds
cp "$SRC/model.pt" "$SRC/metrics.json" /tmp/ckpt/
cat > /tmp/ckpt/dataset-metadata.json << META
{"title": "fa23-bcs-023-checkpoint", "id": "$KUSER/fa23-bcs-023-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
META
kaggle datasets create -p /tmp/ckpt

echo "Data batches for PDC A2 (FA23-BCS-023)." > /tmp/batchds/README.md
cat > /tmp/batchds/dataset-metadata.json << META
{"title": "fa23-bcs-023-batches", "id": "$KUSER/fa23-bcs-023-batches", "licenses": [{"name": "CC0-1.0"}]}
META
kaggle datasets create -p /tmp/batchds

for ds in fa23-bcs-023-checkpoint fa23-bcs-023-batches; do
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$KUSER/$ds" 2>&1 || true); echo "$ds: $s"
    echo "$s" | grep -qi ready && break; sleep 10
  done
done
