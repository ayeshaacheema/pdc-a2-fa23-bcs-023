"""PDC Assignment-2 (FA23-BCS-023): Food-101 training on Kaggle (T4 x2).

Fast pipeline: every image is decoded ONCE into a RAM cache (208x208 uint8,
all CPU cores in parallel); random crops, flips and normalisation then run on
the GPU, so the GPUs are never waiting for JPEG decoding.

Modes (picked automatically):
  * First run : no model.pt attached -> ImageNet-pretrained ResNet-50 trained
                on all of train.txt (15-20 epochs, sized to finish in ~50 min).
  * Retrain   : checkpoint dataset with model.pt attached -> load it, train
                5 epochs on the newest batch_*.csv + 30,000 random train.txt
                images.
Always reports top-1 accuracy on test.txt; writes model.pt + metrics.json to
/kaggle/working.   BENCH=1 -> time one epoch on 1 GPU and on 2 GPUs.
"""
import csv, glob, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

STUDENT_ID = "FA23-BCS-023"
SEED = 1977694851          # from config/FA23-BCS-023.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

INPUT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
EPOCHS_ENV = os.environ.get("EPOCHS")                # force epochs (first run)
TARGET_MIN = float(os.environ.get("TARGET_MIN", 50))  # first-run wall time goal
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30000
BATCH = int(os.environ.get("BATCH", 128))
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
STORE = int(os.environ.get("STORE", 208))   # cached image size
RES = int(os.environ.get("RES", 192))       # network input size (centre crop at test)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------- data ----------
def find(pattern):
    return sorted(glob.glob(str(INPUT / "**" / pattern), recursive=True))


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


def load_one(path):
    """Decode exactly like app/main.py does at serving time."""
    img = Image.open(path)
    img.draft("RGB", (STORE, STORE))
    return np.asarray(img.convert("RGB").resize((STORE, STORE), Image.BILINEAR), dtype=np.uint8)


def cache(food, ids, tag):
    arr = np.empty((len(ids), STORE, STORE, 3), np.uint8)
    paths = [str(Path(food) / "images" / f"{i}.jpg") for i in ids]
    t0 = time.time()
    with Pool(os.cpu_count() or 4) as pool:
        for k, a in enumerate(pool.imap(load_one, paths, chunksize=64)):
            arr[k] = a
            if (k + 1) % 5000 == 0 or k + 1 == len(paths):
                print(f"[cache {tag}] {k + 1}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
    return arr


def gpu_batch(arr, idx, dev, train):
    x = torch.from_numpy(arr[idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    n = x.shape[0]
    if train:   # random-resized-crop + flip + brightness, all on GPU
        s = torch.empty(n, device=dev).uniform_(0.55, 1.0)
        ar = torch.exp(torch.empty(n, device=dev).uniform_(-0.25, 0.25)).sqrt()
        sx, sy = (s * ar).clamp(max=1.0), (s / ar).clamp(max=1.0)
        tx = (torch.rand(n, device=dev) * 2 - 1) * (1 - sx)
        ty = (torch.rand(n, device=dev) * 2 - 1) * (1 - sy)
        flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2] = sx * flip, tx
        theta[:, 1, 1], theta[:, 1, 2] = sy, ty
        grid = F.affine_grid(theta, (n, 3, RES, RES), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        x = (x * (1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.4)).clamp_(0, 1)
    else:       # centre crop, same as transforms.CenterCrop(RES) in the app
        o = (STORE - RES) // 2
        x = x[:, :, o:o + RES, o:o + RES]
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.contiguous(memory_format=torch.channels_last)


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


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()


def step_time(model, dev, arr, labels, k=20):
    """Seconds per training step (forward+backward, no weight update)."""
    crit = nn.CrossEntropyLoss(); model.train()
    for i in range(k + 5):
        if i == 5: sync(); t = time.time()
        idx = np.sort(np.random.randint(0, len(arr), BATCH))
        y = torch.from_numpy(labels[idx]).to(dev)
        with amp():
            loss = crit(model(gpu_batch(arr, idx, dev, True)), y)
        loss.backward(); model.zero_grad(set_to_none=True)
    sync(); return (time.time() - t) / k


def train_epochs(model, dev, arr, labels, epochs, lr, tag):
    steps = len(arr) // BATCH
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = make_scaler(); times = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); loss_sum = correct = n = 0
        perm = np.random.permutation(len(arr))
        for s in range(steps):
            idx = np.sort(perm[s * BATCH:(s + 1) * BATCH])
            x = gpu_batch(arr, idx, dev, True)
            y = torch.from_numpy(labels[idx]).to(dev, non_blocking=True)
            with amp():
                out = model(x); loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
            if (s + 1) % 100 == 0:
                print(f"[{tag}] epoch {ep + 1} step {s + 1}/{steps}  {time.time() - t0:.0f}s", flush=True)
        times.append(time.time() - t0)
        print(f"[{tag}] epoch {ep + 1}/{epochs}  loss={loss_sum / n:.3f}  "
              f"train_acc={correct / n:.3f}  time={times[-1]:.0f}s", flush=True)
    return times


@torch.no_grad()
def recal_bn(model, dev, arr, n=20000):
    """Re-estimate BatchNorm running stats on clean (test-style) train images.
    Fixes the train-mode vs eval-mode gap; uses training data only."""
    m = unwrap(model)
    bns = [x for x in m.modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None   # cumulative average
    m.train()
    idx_all = np.random.RandomState(0).permutation(len(arr))[:n]
    for s in range(0, len(idx_all), 256):
        idx = np.sort(idx_all[s:s + 256])
        with amp():
            m(gpu_batch(arr, idx, dev, False))
    for bn in bns: bn.momentum = 0.1
    m.eval()
    print(f"BatchNorm stats recalibrated on {len(idx_all)} train images", flush=True)


@torch.no_grad()
def evaluate(model, dev, arr, labels):
    model.eval(); correct = 0
    for s in range(0, len(arr), 256):
        idx = np.arange(s, min(s + 256, len(arr)))
        with amp():
            out = model(gpu_batch(arr, idx, dev, False))
        correct += (out.argmax(1).cpu().numpy() == labels[idx]).sum()
    return float(correct) / len(arr)


# ---------- main ----------
def main():
    t_start = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"GPU count: {n_gpus}", [torch.cuda.get_device_name(i) for i in range(n_gpus)], flush=True)
    print(f"CPU cores: {os.cpu_count()}", flush=True)

    hits = find("meta/classes.txt")
    if not hits: sys.exit("Food-101 not found under /kaggle/input (add dansbecker/food-101)")
    food = Path(hits[0]).parent.parent
    print("Food-101 at", food)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    print(f"train={len(train_ids)} test={len(test_ids)}", flush=True)
    lab = lambda ids: np.array([cidx[i.split("/")[0]] for i in ids], dtype=np.int64)

    if os.environ.get("BENCH") == "1":
        arr, y = cache(food, train_ids, "train"), lab(train_ids)
        res = {}
        for g in ([1, n_gpus] if n_gpus > 1 else [n_gpus]):
            m, dev = wrap(build_model(PRETRAINED), g)
            res[f"{g}_gpu_epoch_seconds"] = round(train_epochs(m, dev, arr, y, 1, 0.02, f"bench {g} GPU")[0], 1)
            del m; torch.cuda.empty_cache()
        if n_gpus > 1:
            res["speedup"] = round(res["1_gpu_epoch_seconds"] / res[f"{n_gpus}_gpu_epoch_seconds"], 2)
        (OUT / "bench.json").write_text(json.dumps(res, indent=2))
        print("BENCH", json.dumps(res)); return

    test_arr, test_y = cache(food, test_ids, "test"), lab(test_ids)
    ckpts = find("model.pt")
    if not ckpts:
        # ---------- first run (Part-I) ----------
        print("MODE: first run (no checkpoint found)", flush=True)
        arr, y = cache(food, train_ids, "train"), lab(train_ids)
        model, dev = wrap(build_model(PRETRAINED), n_gpus)
        if EPOCHS_ENV:
            epochs = int(EPOCHS_ENV)
        else:
            st = step_time(model, dev, arr, y)
            ep_s = st * (len(arr) // BATCH) * 1.05
            left = TARGET_MIN * 60 - (time.time() - t_start) - 90
            epochs = int(min(20, max(12, left // ep_s)))
            print(f"step={st:.3f}s  epoch~{ep_s / 60:.1f} min  -> EPOCHS={epochs}", flush=True)
        train_epochs(model, dev, arr, y, epochs, lr=0.02, tag="train")
        recal_bn(model, dev, arr)
        del arr
        acc = evaluate(model, dev, test_arr, test_y)
        metrics = {"accuracy": round(acc, 4), "model_version": "build-0",
                   "trained_on_batch": "none", "gpus": n_gpus,
                   "train_minutes": round((time.time() - t_start) / 60, 1),
                   "student_id": STUDENT_ID, "epochs": epochs}
    else:
        # ---------- retrain (Part-II) ----------
        ck_path = Path(ckpts[0])
        print("MODE: retrain from", ck_path, flush=True)
        prev = json.loads((ck_path.parent / "metrics.json").read_text())
        base = build_model(False)
        base.load_state_dict(torch.load(ck_path, map_location="cpu")["state_dict"])
        model, dev = wrap(base, n_gpus)
        batches = find("batch_*.csv")
        batch_name, b_ids, b_lab = "none", [], []
        if batches:
            bpath = Path(batches[-1]); batch_name = bpath.stem
            with open(bpath) as f:
                for row in csv.DictReader(f):
                    iid, l = row["image_id"].strip(), row["label"].strip()
                    if l in cidx: b_ids.append(iid); b_lab.append(cidx[l])
        print(f"batch={batch_name} rows={len(b_ids)}", flush=True)
        sample = random.Random(int(time.time())).sample(train_ids, min(RETRAIN_SAMPLE, len(train_ids)))
        ids = b_ids + sample
        arr = cache(food, ids, "retrain")
        y = np.concatenate([np.array(b_lab, dtype=np.int64), lab(sample)])
        train_epochs(model, dev, arr, y, RETRAIN_EPOCHS, lr=0.002, tag="retrain")
        recal_bn(model, dev, arr)
        acc = evaluate(model, dev, test_arr, test_y)
        metrics = {"accuracy": round(acc, 4),
                   "model_version": os.environ.get("MODEL_VERSION", "retrain"),
                   "trained_on_batch": batch_name,
                   "gpus": prev.get("gpus", n_gpus),            # Part-I values, unchanged
                   "train_minutes": prev.get("train_minutes"),
                   "student_id": STUDENT_ID,
                   "retrain_minutes": round((time.time() - t_start) / 60, 1),
                   "retrain_gpus": n_gpus}

    torch.save({"state_dict": unwrap(model).state_dict(), "classes": classes,
                "store": STORE, "res": RES}, OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("METRICS", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
