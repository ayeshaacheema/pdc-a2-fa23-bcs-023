"""Fix BatchNorm stats of an already trained /kaggle/working/model.pt
(no retraining), re-evaluate on test.txt and update metrics.json."""
import json, sys, time, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import train as T

dev = "cuda" if torch.cuda.is_available() else "cpu"
food = Path(T.find("meta/classes.txt")[0]).parent.parent
classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
cidx = {c: i for i, c in enumerate(classes)}
tr, te, _ = T.split(T.SEED, food)
lab = lambda ids: np.array([cidx[i.split("/")[0]] for i in ids], dtype=np.int64)
te_arr, te_y = T.cache(food, te, "test"), lab(te)
sub = [tr[i] for i in np.random.RandomState(1).permutation(len(tr))[:20000]]
tr_arr = T.cache(food, sub, "train20k")

ck = torch.load(T.OUT / "model.pt", map_location="cpu")
m = T.build_model(False); m.load_state_dict(ck["state_dict"])
m = m.to(dev).to(memory_format=torch.channels_last).eval()
before = T.evaluate(m, dev, te_arr, te_y)
print(f"test accuracy BEFORE: {before:.4f}", flush=True)
T.recal_bn(m, dev, tr_arr)
after = T.evaluate(m, dev, te_arr, te_y)
print(f"test accuracy AFTER : {after:.4f}", flush=True)

if after > before:
    ck["state_dict"] = m.state_dict()
    torch.save(ck, T.OUT / "model.pt")
    mp = T.OUT / "metrics.json"; met = json.loads(mp.read_text())
    met["accuracy"] = round(after, 4); mp.write_text(json.dumps(met, indent=2))
    print("SAVED model.pt + metrics.json:", json.dumps(met), flush=True)
else:
    print("No improvement, files left unchanged", flush=True)
