"""PDC Assignment-2 (FA23-BCS-023): Food-101 training on Kaggle (T4 x2).

Two modes, picked automatically:
  * First run  : no model.pt in any attached dataset -> ImageNet-pretrained
                 ResNet-50, trained on all of train.txt for EPOCHS epochs.
  * Retrain    : a checkpoint dataset with model.pt is attached -> load it and
                 train 5 epochs on the newest data batch + 30,000 random
                 train.txt images.
Always evaluates top-1 accuracy on test.txt and writes model.pt + metrics.json
to /kaggle/working.

Optional: BENCH=1 python train.py  -> times one epoch on 1 GPU and on 2 GPUs,
writes bench.json and exits (for the Speedup section of the report).
"""
import csv, glob, json, os, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-023"
SEED = 1977694851          # from config/FA23-BCS-023.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

INPUT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
EPOCHS = int(os.environ.get("EPOCHS", 15))          # first run
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30000
BATCH = int(os.environ.get("BATCH", 128))           # total, split across GPUs
WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 4))
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
IMG = 224

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
TEST_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMG),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


# ---------- data ----------
def find_one(pattern):
    hits = sorted(glob.glob(str(INPUT / "**" / pattern), recursive=True))
    return hits


def split(seed, food_dir, tr=0.70, te=0.20):
    """Same logic as split.py (the grader's script), so test.txt is identical."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


class Food(Dataset):
    def __init__(self, food_dir, items, tf):
        self.img_dir = Path(food_dir) / "images"
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        img = Image.open(self.img_dir / f"{image_id}.jpg")
        img.draft("RGB", (256, 256))           # faster JPEG decode
        return self.tf(img.convert("RGB")), y


def loader(ds, shuffle):
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=WORKERS,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle,
                      persistent_workers=WORKERS > 0)


# ---------- model ----------
def build_model(pretrained):
    w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 101)
    return m


def wrap(model, n_gpus):
    dev = torch.device("cuda:0" if n_gpus else "cpu")
    model = model.to(dev).to(memory_format=torch.channels_last)
    if n_gpus > 1:
        model = nn.DataParallel(model, device_ids=list(range(n_gpus)))
    return model, dev


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def amp():
    return torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available())


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())


def train_epochs(model, dev, dl, epochs, lr, tag):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = make_scaler()
    times = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); loss_sum = correct = n = 0
        for x, y in dl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with amp():
                out = model(x); loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
            step = n // len(y)
            if step % 50 == 0:
                print(f"[{tag}] epoch {ep + 1} step {step}/{len(dl)}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        times.append(time.time() - t0)
        print(f"[{tag}] epoch {ep + 1}/{epochs}  loss={loss_sum / n:.3f}  "
              f"train_acc={correct / n:.3f}  time={times[-1]:.0f}s", flush=True)
    return times


@torch.no_grad()
def evaluate(model, dev, dl):
    model.eval(); correct = n = 0
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with amp():
            out = model(x)
        correct += (out.argmax(1).cpu() == y).sum().item(); n += len(y)
    return correct / n


# ---------- main ----------
def main():
    t_start = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"GPU count: {n_gpus}", [torch.cuda.get_device_name(i) for i in range(n_gpus)], flush=True)

    hits = find_one("meta/classes.txt")
    if not hits: sys.exit("Food-101 not found under /kaggle/input (add dansbecker/food-101)")
    food = Path(hits[0]).parent.parent
    print("Food-101 at", food)

    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    print(f"train={len(train_ids)} test={len(test_ids)}")
    to_items = lambda ids: [(i, cidx[i.split("/")[0]]) for i in ids]
    test_dl = loader(Food(food, to_items(test_ids), TEST_TF), shuffle=False)

    # --- optional 1-GPU vs 2-GPU benchmark ---
    if os.environ.get("BENCH") == "1":
        dl = loader(Food(food, to_items(train_ids), TRAIN_TF), shuffle=True)
        res = {}
        for g in [1, n_gpus] if n_gpus > 1 else [max(n_gpus, 0)]:
            m, dev = wrap(build_model(PRETRAINED), g)
            res[f"{g}_gpu_epoch_seconds"] = round(train_epochs(m, dev, dl, 1, 0.02, f"bench {g} GPU")[0], 1)
            del m; torch.cuda.empty_cache()
        if "1_gpu_epoch_seconds" in res and f"{n_gpus}_gpu_epoch_seconds" in res and n_gpus > 1:
            res["speedup"] = round(res["1_gpu_epoch_seconds"] / res[f"{n_gpus}_gpu_epoch_seconds"], 2)
        (OUT / "bench.json").write_text(json.dumps(res, indent=2))
        print("BENCH", json.dumps(res)); return

    ckpts = find_one("model.pt")
    if not ckpts:
        # ---------- first run (Part-I) ----------
        print("MODE: first run (no checkpoint found)")
        model, dev = wrap(build_model(PRETRAINED), n_gpus)
        dl = loader(Food(food, to_items(train_ids), TRAIN_TF), shuffle=True)
        train_epochs(model, dev, dl, EPOCHS, lr=0.02, tag="train")
        acc = evaluate(model, dev, test_dl)
        metrics = {"accuracy": round(acc, 4), "model_version": "build-0",
                   "trained_on_batch": "none", "gpus": n_gpus,
                   "train_minutes": round((time.time() - t_start) / 60, 1),
                   "student_id": STUDENT_ID}
    else:
        # ---------- retrain (Part-II) ----------
        ck_path = Path(ckpts[0])
        print("MODE: retrain from", ck_path)
        prev = json.loads((ck_path.parent / "metrics.json").read_text())
        base = build_model(False)
        base.load_state_dict(torch.load(ck_path, map_location="cpu")["state_dict"])
        model, dev = wrap(base, n_gpus)

        batches = find_one("batch_*.csv")
        batch_name, batch_items = "none", []
        if batches:
            bpath = Path(batches[-1]); batch_name = bpath.stem
            with open(bpath) as f:
                for row in csv.DictReader(f):
                    iid, lab = row["image_id"].strip(), row["label"].strip()
                    if lab in cidx: batch_items.append((iid, cidx[lab]))
        print(f"batch={batch_name} rows={len(batch_items)}")
        sample = random.Random(int(time.time())).sample(train_ids, min(RETRAIN_SAMPLE, len(train_ids)))
        dl = loader(Food(food, batch_items + to_items(sample), TRAIN_TF), shuffle=True)
        train_epochs(model, dev, dl, RETRAIN_EPOCHS, lr=0.002, tag="retrain")
        acc = evaluate(model, dev, test_dl)
        metrics = {"accuracy": round(acc, 4),
                   "model_version": os.environ.get("MODEL_VERSION", "retrain"),
                   "trained_on_batch": batch_name,
                   "gpus": prev.get("gpus", n_gpus),                 # Part-I values, unchanged
                   "train_minutes": prev.get("train_minutes"),
                   "student_id": STUDENT_ID,
                   "retrain_minutes": round((time.time() - t_start) / 60, 1),
                   "retrain_gpus": n_gpus}

    torch.save({"state_dict": unwrap(model).state_dict(), "classes": classes}, OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("METRICS", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
