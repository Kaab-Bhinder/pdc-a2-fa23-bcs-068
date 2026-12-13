#!/usr/bin/env bash
# =============================================================================
# PDC A2 - Jenkins "Execute shell" build step  (FA23-BCS-068)
# push -> new data batch? -> Kaggle dataset version -> Kaggle retrain (T4 x2)
#      -> download model.pt + metrics.json -> gate -> docker build/push/run
#
# Needs (Jenkins credential bindings):
#   KAGGLE_API_TOKEN               secret text  (Kaggle API token)
#   DOCKERHUB_USER / DOCKERHUB_TOKEN  username + password (Docker Hub access token)
# Optional:  BOOTSTRAP=1  -> first full training run (no batch file needed)
# =============================================================================
set -euo pipefail

KAGGLE_USER="${KAGGLE_USER:-kaabbhinder}"
ROLL="fa23-bcs-068"
BATCH_DS="$KAGGLE_USER/$ROLL-batches"
CKPT_DS="$KAGGLE_USER/$ROLL-ckpt"
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL-train"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
CONTAINER="food101"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"
BUILD_NUMBER="${BUILD_NUMBER:-0}"
KERNEL_TIMEOUT_MIN="${KERNEL_TIMEOUT_MIN:-720}"   # instructor update: wait up to 12 h; fail only on a Kaggle error
BOOTSTRAP="${BOOTSTRAP:-0}"
DEPLOY_ONLY="${DEPLOY_ONLY:-false}"   # true -> deploy model.pt/metrics.json already in the checkpoint dataset (no training)
[[ "$DEPLOY_ONLY" == "1" ]] && DEPLOY_ONLY=true

export KAGGLE_API_TOKEN
WORK="$(pwd)/work"
rm -rf "$WORK"; mkdir -p "$WORK"
log() { echo "[$(date '+%H:%M:%S')] $*"; }
fail() { echo "ERROR: $*" >&2; exit 1; }

wait_dataset_ready() {   # $1 = dataset ref
  local i s
  for i in $(seq 1 60); do
    s="$( (kaggle datasets status "$1" 2>&1 || true) | tail -1 | tr '[:upper:]' '[:lower:]')"
    log "dataset $1 status: $s"
    [[ "$s" == *ready* ]] && return 0
    [[ "$s" == *error* ]] && fail "dataset $1 failed to process"
    sleep 10
  done
  fail "dataset $1 not ready after 10 minutes"
}

# ---------------------------------------------------------------- (0) deploy-only
if [[ "$DEPLOY_ONLY" == "true" ]]; then
  log "DEPLOY_ONLY mode: deploying the model already in $CKPT_DS (trained in a Kaggle notebook session)"
  mkdir -p "$WORK/out"
  kaggle datasets download "$CKPT_DS" -p "$WORK/out" --unzip -o
  ls -lh "$WORK/out"
  [[ -f "$WORK/out/model.pt" && -f "$WORK/out/metrics.json" ]] || fail "model.pt / metrics.json not found in $CKPT_DS"
  BATCH_NAME="none"
fi

# ---------------------------------------------------------------- (1) new batch?
if [[ "$DEPLOY_ONLY" == "true" ]]; then
  :
elif [[ "$BOOTSTRAP" == "1" ]]; then
  log "BOOTSTRAP mode: first full training run"
  BATCH_NAME="none"
  KERNEL_TIMEOUT_MIN=720
else
  BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n 1 || true)"
  if [[ -z "$BATCH_FILE" ]]; then
    log "No batch file added/changed under data/ in the latest commit - nothing to do."
    exit 0
  fi
  BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
  log "New batch: $BATCH_FILE  ($(($(wc -l < "$BATCH_FILE") - 1)) rows)"

  mkdir -p "$WORK/batchds"
  cp "$BATCH_FILE" "$WORK/batchds/"
  printf '{"batch": "%s", "file": "%s", "build": "build-%s"}\n' \
    "$BATCH_NAME" "$(basename "$BATCH_FILE")" "$BUILD_NUMBER" > "$WORK/batchds/latest.json"
  printf '{"id": "%s"}\n' "$BATCH_DS" > "$WORK/batchds/dataset-metadata.json"
  log "Uploading batch as a new version of $BATCH_DS"
  kaggle datasets version -p "$WORK/batchds" -m "$BATCH_NAME (jenkins build-$BUILD_NUMBER)"
  sleep 15
  wait_dataset_ready "$BATCH_DS"
fi

# ---------------------------------------------------------------- (2) start training on Kaggle
if [[ "$DEPLOY_ONLY" != "true" ]]; then
mkdir -p "$WORK/kernel"
cp kaggle/train.py "$WORK/kernel/"
sed "s/__KAGGLE_USER__/$KAGGLE_USER/g" kaggle/kernel-metadata.json > "$WORK/kernel/kernel-metadata.json"
PUSH_TS="$(date +%s)"
log "Pushing kernel $KERNEL (GPU T4 x2)"
kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

# ---------------------------------------------------------------- (3) poll until finished
# Kaggle may queue GPU runs for a long time: keep waiting while the kernel is queued or
# running (up to 12 hours, instructor update) and fail only if Kaggle reports an error.
HARD_CAP_MIN="${HARD_CAP_MIN:-720}"   # queue + run: up to 12 hours
HARD_DEADLINE=$(( PUSH_TS + HARD_CAP_MIN * 60 ))
RUN_DEADLINE=""
sleep 30
while true; do
  S="$( (kaggle kernels status "$KERNEL" 2>&1 || true) | tail -1 | tr '[:upper:]' '[:lower:]')"
  NOW=$(date +%s)
  if [[ -z "$RUN_DEADLINE" && "$S" == *running* ]]; then
    RUN_DEADLINE=$(( NOW + KERNEL_TIMEOUT_MIN * 60 ))
    log "kernel left the queue after $(( (NOW - PUSH_TS) / 60 )) min; run timeout = $KERNEL_TIMEOUT_MIN min"
  fi
  log "kernel status: $S"
  if [[ "$S" != *'has status'* ]]; then
    log "  (status check did not answer - temporary API/network problem, still waiting)"
  elif [[ "$S" == *complete* ]]; then
    break
  elif [[ "$S" == *kernelworkerstatus.error* || "$S" == *cancel* ]]; then
    kaggle kernels output "$KERNEL" -p "$WORK/out" -o >/dev/null 2>&1 || true
    tail -n 40 "$WORK"/out/*.log 2>/dev/null || true
    fail "Kaggle run failed: $S"
  fi
  [[ -n "$RUN_DEADLINE" ]] && (( NOW > RUN_DEADLINE )) && fail "Kaggle run did not finish within $KERNEL_TIMEOUT_MIN minutes"
  (( NOW > HARD_DEADLINE )) && fail "Kaggle queue + run exceeded $HARD_CAP_MIN minutes"
  sleep 30
done

# ---------------------------------------------------------------- (4) download outputs
mkdir -p "$WORK/out"
kaggle kernels output "$KERNEL" -p "$WORK/out" -o
[[ -f "$WORK/out/model.pt" && -f "$WORK/out/metrics.json" ]] || fail "model.pt / metrics.json missing in kernel output"
python3 - "$WORK/out/metrics.json" "$PUSH_TS" "$BATCH_NAME" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["finished_at"] > int(sys.argv[2]), "metrics.json is from an OLD kernel run"
assert m["trained_on_batch"] == sys.argv[3], f"kernel trained on {m['trained_on_batch']}, expected {sys.argv[3]}"
print("new model:", json.dumps({k: m[k] for k in ("accuracy", "trained_on_batch", "gpus", "train_minutes", "run_minutes")}))
PY
fi   # end of training steps (2)-(4)

# ---------------------------------------------------------------- gate
NEW_ACC="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["accuracy"])' "$WORK/out/metrics.json")"
CUR_ACC="$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null \
           | python3 -c 'import json,sys;print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)"
log "accuracy: new=$NEW_ACC  running=$CUR_ACC"

if python3 -c 'import sys;sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$CUR_ACC"; then
  VERSION="build-$BUILD_NUMBER"
  python3 - "$WORK/out/metrics.json" "$VERSION" <<'PY'
import json, sys
p = sys.argv[1]; m = json.load(open(p)); m["model_version"] = sys.argv[2]
json.dump(m, open(p, "w"), indent=2)
PY
  mkdir -p model
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" model/

  log "Uploading model.pt as a new version of $CKPT_DS"
  mkdir -p "$WORK/ckpt"
  cp model/model.pt model/metrics.json "$WORK/ckpt/"
  printf '{"id": "%s"}\n' "$CKPT_DS" > "$WORK/ckpt/dataset-metadata.json"
  kaggle datasets version -p "$WORK/ckpt" -m "$VERSION acc=$NEW_ACC"
  sleep 15
  wait_dataset_ready "$CKPT_DS"

  log "docker build $IMAGE:latest + :$VERSION"
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
  docker push "$IMAGE:$VERSION"
  docker push "$IMAGE:latest"

  log "Replacing running container"
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:$VERSION"
  for i in $(seq 1 30); do
    curl -fsS --max-time 5 "$APP_URL/accuracy" >/dev/null 2>&1 && break
    sleep 3
  done
  curl -fsS "$APP_URL/accuracy"; echo
  docker image prune -f >/dev/null 2>&1 || true
  echo "model deployed"
else
  echo "model rejected"
fi
exit 0
