"""PDC Assignment 2 - Food-101 training / retraining script (runs on Kaggle, GPU T4 x2).

Two cases:
  * First run (checkpoint dataset has no model.pt): ImageNet-pretrained ResNet-50,
    trained on all of train.txt for 15-20 epochs. Epoch 1 runs on 1 GPU and the
    remaining epochs on 2 GPUs (DataParallel) so the 1-GPU vs 2-GPU epoch time is
    measured in the same run.
  * Later runs (checkpoint dataset has model.pt): load it and train 5 more epochs on
    the new batch rows + 30,000 random train.txt images.
Always evaluates top-1 accuracy on test.txt and writes model.pt + metrics.json to
/kaggle/working (downloaded by Jenkins with `kaggle kernels output`).
"""
import os, sys, json, time, random, math, csv
from pathlib import Path

T0 = time.time()

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision
from torchvision import transforms as T
from torchvision.io import decode_jpeg, ImageReadMode

# ---------------------------------------------------------------- settings
STUDENT_ID = "FA23-BCS-068"
SEED = 614173557            # from config/FA23-BCS-068.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2
FIRST_EPOCHS_MIN, FIRST_EPOCHS_MAX = 15, 20
TARGET_FIRST_MINUTES = 45   # pick #epochs (15..20) so the first run lasts ~45-60 min
TRAIN_SIZE = 192            # training crop; JPEGs decoded at reduced scale (CPU is the bottleneck)
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30000
BATCH = 128                 # batch for the 1-GPU timing epoch
BATCH_MULTI = 256           # global batch on 2 GPUs (128 per GPU; DataParallel needs big per-GPU work)
WORKERS = max(2, os.cpu_count() or 2)
OUT = Path("/kaggle/working")
INP = Path("/kaggle/input")

print("python", sys.version.split()[0], "| torch", torch.__version__,
      "| torchvision", torchvision.__version__)
N_GPU = torch.cuda.device_count()
print(f"GPU count: {N_GPU}")
for i in range(N_GPU):
    print(f"  cuda:{i} = {torch.cuda.get_device_name(i)}")
assert N_GPU >= 1, "No GPU - enable the T4 x2 accelerator"
DEV = torch.device("cuda:0")
torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------- split.py (identical logic)
def split(seed, food_dir, tr=0.70, te=0.20):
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


# ---------------------------------------------------------------- locate inputs
def walk_find(root, want_file, skip_dirs=("images",)):
    """Find files called want_file under root without descending into image folders."""
    hits = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip_dirs]
        if want_file in files:
            hits.append(Path(d) / want_file)
    return sorted(hits)

def find_food(root):
    for p in walk_find(root, "classes.txt"):
        if p.parent.name == "meta" and (p.parent.parent / "images").is_dir():
            return p.parent.parent
    return None

food_dir = find_food(INP)
if food_dir is None:   # fallback: dataset mounted as a raw zip -> extract to local disk
    import zipfile
    zips = [p for p in INP.rglob("*.zip") if "food" in p.name.lower()]
    assert zips, "Food-101 not found under /kaggle/input"
    dst = Path("/tmp/food101"); dst.mkdir(exist_ok=True)
    print("extracting", zips[0], "->", dst, flush=True)
    zipfile.ZipFile(zips[0]).extractall(dst)
    food_dir = find_food(dst)
assert food_dir is not None, "Food-101 (meta/ + images/) not found"
IMG_DIR = food_dir / "images"
print("Food-101 folder:", food_dir)

ckpt_model = next((p for p in walk_find(INP, "model.pt") if "food" not in str(p).lower()), None)
ckpt_metrics = (ckpt_model.parent / "metrics.json") if ckpt_model else None
latest = walk_find(INP, "latest.json")
print("checkpoint model:", ckpt_model)
print("batch pointer   :", latest)

train_ids, test_ids, _ = split(SEED, food_dir, TRAIN_FRAC, TEST_FRAC)
print(f"split: train={len(train_ids)} test={len(test_ids)}")
CLASSES = sorted({i.split("/")[0] for i in train_ids})
C2I = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == 101


# ---------------------------------------------------------------- data
def load_rgb(path, size):
    im = Image.open(path)
    im.draft("RGB", (size, size))   # fast JPEG decode at reduced scale (>= size)
    return im.convert("RGB")

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# Training: decode at 1/2 scale (draft 192 -> ~256x192 instead of 512x384) and keep uint8;
# normalisation happens on the GPU. This cuts CPU work per image ~3x so 2 GPUs stay busy.
# Test-time preprocessing is unchanged and identical to app/main.py (Resize 256, CenterCrop 224).
train_tf = T.Compose([T.RandomResizedCrop(TRAIN_SIZE, scale=(0.25, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.PILToTensor()])
test_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

class Food(Dataset):
    def __init__(self, items, tf, draft):
        self.items, self.tf, self.draft = items, tf, draft
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        img_id, y = self.items[i]
        return self.tf(load_rgb(IMG_DIR / f"{img_id}.jpg", self.draft)), y

def items_from_ids(ids):
    return [(i, C2I[i.split("/")[0]]) for i in ids]

class RawFood(Dataset):
    """Training set: workers only read the JPEG bytes; decoding + augmentation run on the GPU."""
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        img_id, y = self.items[i]
        with open(IMG_DIR / f"{img_id}.jpg", "rb") as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8), y

def raw_collate(b):
    return [d for d, _ in b], torch.tensor([y for _, y in b])

def loader(items, train, bs=None):
    if train:
        return DataLoader(RawFood(items), batch_size=bs or BATCH_MULTI, shuffle=True, collate_fn=raw_collate,
                          num_workers=WORKERS, drop_last=True, persistent_workers=False, prefetch_factor=8)
    ds = Food(items, test_tf, 256)   # test: same CPU preprocessing as app/main.py
    return DataLoader(ds, batch_size=256, shuffle=False, num_workers=WORKERS, pin_memory=True,
                      persistent_workers=False, prefetch_factor=4)

def decode_one(d):
    try:
        return decode_jpeg(d, mode=ImageReadMode.RGB, device=DEV)
    except Exception:   # rare odd JPEG -> decode on CPU with PIL
        import io
        im = Image.open(io.BytesIO(d.numpy().tobytes())).convert("RGB")
        return T.functional.pil_to_tensor(im).to(DEV)

def gpu_train_batch(datas):
    """nvJPEG decode + RandomResizedCrop + flip + colour jitter + normalise, all on the GPU."""
    try:
        imgs = decode_jpeg(datas, mode=ImageReadMode.RGB, device=DEV)
    except Exception:
        imgs = [decode_one(d) for d in datas]
    S = TRAIN_SIZE
    out = torch.empty((len(imgs), 3, S, S), dtype=torch.float32, device=DEV)
    for k, im in enumerate(imgs):
        i, j, h, w = T.RandomResizedCrop.get_params(im, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3))
        c = torch.nn.functional.interpolate(im[None, :, i:i + h, j:j + w].float(), size=(S, S),
                                            mode="bilinear", antialias=True, align_corners=False)[0]
        out[k] = c.flip(-1) if random.random() < 0.5 else c
    n = out.shape[0]
    f = lambda: torch.empty(n, 1, 1, 1, device=DEV).uniform_(0.8, 1.2)
    out = out * f()                                                   # brightness
    gray = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3])
    m = gray.mean(dim=(2, 3), keepdim=True)
    out = (out - m) * f() + m                                         # contrast
    gray = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3])
    out = (out - gray) * f() + gray                                   # saturation
    out = out.clamp_(0, 255)
    return ((out - MEAN_T) / STD_T).contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------- model
def build_model(pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m

first_run = ckpt_model is None
batch_name, batch_items = "none", []

if first_run:
    print("=== FIRST RUN: ImageNet-pretrained ResNet-50 on all of train.txt ===")
    model = build_model(pretrained=True)
    train_items = items_from_ids(train_ids)
    prev = {}
else:
    print("=== RETRAIN: loading previous model.pt ===")
    model = build_model(pretrained=False)
    ck = torch.load(ckpt_model, map_location="cpu")
    model.load_state_dict(ck["state_dict"])
    assert ck["classes"] == CLASSES
    prev = json.load(open(ckpt_metrics)) if ckpt_metrics and ckpt_metrics.exists() else {}
    assert latest, "latest.json (batch pointer) not found"
    info = json.load(open(latest[0]))
    batch_name = info["batch"]
    bfile = latest[0].parent / info["file"]
    with open(bfile, newline="") as f:
        for r in csv.DictReader(f):
            img_id, lab = r["image_id"].strip(), r["label"].strip()
            if lab in C2I and (IMG_DIR / f"{img_id}.jpg").exists():
                batch_items.append((img_id, C2I[lab]))   # class always taken from label column
    test_set = set(test_ids)
    n_before = len(batch_items)
    batch_items = [b for b in batch_items if b[0] not in test_set]  # never train on test images
    print(f"batch {batch_name}: {len(batch_items)} usable rows (dropped {n_before-len(batch_items)} test-overlap rows)")
    rng = random.Random(int(time.time()))
    replay = rng.sample(train_ids, RETRAIN_SAMPLE)
    train_items = batch_items + items_from_ids(replay)

model = model.to(DEV).to(memory_format=torch.channels_last)
MEAN_T = torch.tensor(MEAN, device=DEV).view(1, 3, 1, 1) * 255
STD_T = torch.tensor(STD, device=DEV).view(1, 3, 1, 1) * 255
train_dl = loader(train_items, True, BATCH_MULTI if N_GPU > 1 else BATCH)
train_dl1 = loader(train_items, True, BATCH) if first_run else None   # 1-GPU timing epoch
test_dl = loader(items_from_ids(test_ids), False)
steps_per_epoch = len(train_dl)
print(f"train images: {len(train_items)}  steps/epoch: {steps_per_epoch}")

if first_run:
    lr_max, wd = 0.06, 5e-5
else:
    lr_max, wd = 0.002, 5e-5

params_bn = [p for n, p in model.named_parameters() if p.ndim <= 1]
params_w = [p for n, p in model.named_parameters() if p.ndim > 1]
opt = torch.optim.SGD([{"params": params_w, "weight_decay": wd},
                       {"params": params_bn, "weight_decay": 0}],
                      lr=lr_max, momentum=0.9, nesterov=True)
scaler = torch.amp.GradScaler("cuda")
crit = nn.CrossEntropyLoss(label_smoothing=0.1)

def set_lr(step, total):
    warm = steps_per_epoch if first_run else 0
    if step < warm:
        lr = lr_max * (step + 1) / warm
    else:
        lr = 0.5 * lr_max * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr

def run_epoch(net, ep, total_steps, start_step, dl=None):
    dl = dl or train_dl
    scale = steps_per_epoch / len(dl)   # lr schedule is counted in BATCH_MULTI steps
    net.train()
    t, seen, loss_sum, correct = time.time(), 0, 0.0, 0
    for i, (datas, y) in enumerate(dl):
        x = gpu_train_batch(datas)
        y = y.to(DEV, non_blocking=True)
        lr = set_lr(int(start_step + i * scale), total_steps)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
            loss = crit(out, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        seen += y.size(0); loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        if i % 100 == 0:
            print(f"  ep{ep} it{i}/{len(dl)} loss={loss.item():.3f} lr={lr:.4f} "
                  f"{seen/(time.time()-t):.0f} img/s", flush=True)
    torch.cuda.synchronize()
    return time.time() - t, loss_sum / seen, correct / seen

@torch.no_grad()
def evaluate(net):
    net.eval()
    correct = total = 0
    for x, y in test_dl:
        x = x.to(DEV, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            correct += (net(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total

net_multi = nn.DataParallel(model) if N_GPU > 1 else model
epoch_log = []
t_train = time.time()

if first_run:
    # epoch 1 on ONE GPU (timing reference), then decide the number of epochs.
    total_guess = FIRST_EPOCHS_MAX * steps_per_epoch
    sec1, l, a = run_epoch(model, 1, total_guess, 0, train_dl1)
    epoch_log.append({"epoch": 1, "gpus": 1, "sec": round(sec1, 1), "loss": round(l, 4), "train_acc": round(a, 4)})
    print(f"epoch 1 [1 GPU]: {sec1:.1f}s loss={l:.3f} acc={a:.3f}", flush=True)
    sec2, l, a = run_epoch(net_multi, 2, total_guess, steps_per_epoch)
    epoch_log.append({"epoch": 2, "gpus": N_GPU, "sec": round(sec2, 1), "loss": round(l, 4), "train_acc": round(a, 4)})
    print(f"epoch 2 [{N_GPU} GPUs]: {sec2:.1f}s loss={l:.3f} acc={a:.3f}", flush=True)
    elapsed = (time.time() - T0) / 60
    want = int(math.ceil(2 + (TARGET_FIRST_MINUTES - elapsed) * 60 / sec2))
    n_epochs = min(FIRST_EPOCHS_MAX, max(FIRST_EPOCHS_MIN, want))
    print(f"--> training for {n_epochs} epochs in total", flush=True)
    total_steps = n_epochs * steps_per_epoch
    for ep in range(3, n_epochs + 1):
        s, l, a = run_epoch(net_multi, ep, total_steps, (ep - 1) * steps_per_epoch)
        epoch_log.append({"epoch": ep, "gpus": N_GPU, "sec": round(s, 1), "loss": round(l, 4), "train_acc": round(a, 4)})
        print(f"epoch {ep} [{N_GPU} GPUs]: {s:.1f}s loss={l:.3f} acc={a:.3f}", flush=True)
else:
    n_epochs = RETRAIN_EPOCHS
    total_steps = n_epochs * steps_per_epoch
    for ep in range(1, n_epochs + 1):
        s, l, a = run_epoch(net_multi, ep, total_steps, (ep - 1) * steps_per_epoch)
        epoch_log.append({"epoch": ep, "gpus": N_GPU, "sec": round(s, 1), "loss": round(l, 4), "train_acc": round(a, 4)})
        print(f"epoch {ep} [{N_GPU} GPUs]: {s:.1f}s loss={l:.3f} acc={a:.3f}", flush=True)

acc = evaluate(net_multi)
run_minutes = (time.time() - T0) / 60
print(f"TEST top-1 accuracy on test.txt ({len(test_ids)} images): {acc:.4f}")
print(f"total kernel time: {run_minutes:.1f} min")

# ---------------------------------------------------------------- outputs
torch.save({"arch": "resnet50", "classes": CLASSES, "state_dict": model.state_dict()}, OUT / "model.pt")
metrics = {
    "accuracy": round(acc, 4),
    "model_version": "pending",                       # set to build-<N> by Jenkins
    "trained_on_batch": batch_name,
    "gpus": prev.get("gpus", N_GPU) if not first_run else N_GPU,
    "train_minutes": prev.get("train_minutes") if not first_run else round(run_minutes, 1),
    "student_id": STUDENT_ID,
    # extra info (not read by the grader)
    "run_type": "first" if first_run else "retrain",
    "run_minutes": round(run_minutes, 1),
    "epochs": n_epochs,
    "train_images": len(train_items),
    "batch_rows_used": len(batch_items),
    "epoch_log": epoch_log,
    "epoch_sec_1gpu": prev.get("epoch_sec_1gpu") if not first_run else epoch_log[0]["sec"],
    "epoch_sec_2gpu": prev.get("epoch_sec_2gpu") if not first_run else epoch_log[1]["sec"],
    "first_run_minutes": prev.get("first_run_minutes", prev.get("train_minutes")) if not first_run else round(run_minutes, 1),
    "finished_at": int(time.time()),
}
if not first_run:
    metrics["retrain_minutes"] = round(run_minutes, 1)
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
print(json.dumps({k: v for k, v in metrics.items() if k != "epoch_log"}, indent=2))

if first_run:
    # handy for testing the pipeline: a 1,000-row batch made from our OWN train.txt
    rng = random.Random(1)
    with open(OUT / "sample_batch.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image_id", "label"])
        for i in rng.sample(train_ids, 1000):
            w.writerow([i, i.split("/")[0]])
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
print("done")
