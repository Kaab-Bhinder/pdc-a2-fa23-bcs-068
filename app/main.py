"""Food-101 classifier REST service (FastAPI).

GET  /accuracy -> metrics of the model that is actually being served (from metrics.json)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io, json, os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count() or 1)))

METRICS = json.load(open(MODEL_DIR / "metrics.json"))
_ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = _ck["classes"]
MODEL = torchvision.models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ck["state_dict"])
MODEL.eval()
del _ck

# exactly the same test-time preprocessing as kaggle/train.py
TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 classifier", version=METRICS.get("model_version", "?"))


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/accuracy", "/predict"],
            "model_version": METRICS.get("model_version")}


@app.get("/accuracy")
def accuracy():
    keys = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]
    return {k: METRICS.get(k) for k in keys}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (256, 256))
        im = im.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    with torch.inference_mode():
        p = torch.softmax(MODEL(TF(im).unsqueeze(0)), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
