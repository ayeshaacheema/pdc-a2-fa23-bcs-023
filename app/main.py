"""Food-101 classifier API (FA23-BCS-023).
GET  /accuracy -> metrics of the model being served (from metrics.json)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io, json, os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

BASE = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent))
METRICS = json.loads((BASE / "metrics.json").read_text())
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(max(1, os.cpu_count() or 1))
ckpt = torch.load(BASE / "model.pt", map_location="cpu")
CLASSES = ckpt["classes"]
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

STORE, RES = ckpt.get("store", 208), ckpt.get("res", 192)   # same as training
TF = transforms.Compose([
    transforms.CenterCrop(RES), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 FA23-BCS-023")


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS.get(k) for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read()))
        img.draft("RGB", (STORE, STORE))   # decode exactly like training
        img = img.convert("RGB").resize((STORE, STORE), Image.BILINEAR)
        x = TF(img).unsqueeze(0)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
