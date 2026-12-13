# pdc-a2-fa23-bcs-068 — Food-101 multi-GPU training, containerized serving, Jenkins retraining

CSC334 Parallel & Distributed Computing, Assignment 2 — Muhammad Kaab Bhinder (FA23-BCS-068)

## Layout
| Path | What |
|---|---|
| `config/FA23-BCS-068.json` | personal config (seed 614173557) |
| `split.py` | instructor's split script (unchanged) |
| `data/` | data batches (`batch_XX.csv`, columns `image_id,label`) — a push here triggers retraining |
| `kaggle/train.py` | Kaggle training script (first run + retrain), ResNet-50, GPU T4 x2 |
| `kaggle/kernel-metadata.json` | Kaggle kernel config (GPU, internet, Food-101 + batch + checkpoint datasets) |
| `app/` | FastAPI service: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU image serving `model/model.pt` + `model/metrics.json` |
| `ci/jenkins_build.sh` | the Jenkins "Execute shell" build step |

## How it works
1. **Training (Kaggle, 2×T4).** `train.py` rebuilds the personal split with the same logic as `split.py`
   (70,700 train / 20,200 test). If the checkpoint dataset has no `model.pt` it fine-tunes an
   ImageNet ResNet-50 on all of train.txt for 15–20 epochs (epoch 1 on 1 GPU, the rest on 2 GPUs via
   `DataParallel`, AMP, cosine LR). Otherwise it loads `model.pt` and trains 5 epochs on the new batch +
   30,000 random train.txt images. It reports top-1 accuracy on test.txt and writes `model.pt` + `metrics.json`.
2. **Serving.** The Docker image contains the model and its `metrics.json`, so `/accuracy` always
   describes the served model.
3. **Jenkins.** On every GitHub push: detect a new `data/*.csv` in the last commit → upload it as a new
   version of the private Kaggle dataset `fa23-bcs-068-batches` → `kaggle kernels push --accelerator NvidiaTeslaT4`
   → poll status (40 min timeout) → `kaggle kernels output` → compare with the running app's accuracy →
   if better: new checkpoint dataset version, `docker build`, push `:latest` + `:build-N`, replace the
   container, print `model deployed`; else print `model rejected`.

## API
```
GET  /accuracy  -> {"accuracy": 0.8123, "model_version": "build-17", "trained_on_batch": "none",
                    "gpus": 2, "train_minutes": 58.4, "student_id": "FA23-BCS-068"}
POST /predict   (multipart field "image") -> {"label": "apple_pie", "confidence": 0.93}
```

## First deployment (run once on the VM)
```
BOOTSTRAP=1 KAGGLE_API_TOKEN=... DOCKERHUB_USER=... DOCKERHUB_TOKEN=... bash ci/jenkins_build.sh
```
