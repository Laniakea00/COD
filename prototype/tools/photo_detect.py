"""Photo detector of built elements (pedestals, foundations, column heads), trained on the automatic labels of
photo_labels.py - no manual labelling - and checked on a survey it has never seen.

  python photo_detect.py train  --train 2026-11-01 2026-11-04 2026-11-07 2026-11-11 [--epochs 12]
  python photo_detect.py eval   --test 2026-11-16
  python photo_detect.py vote   --test 2026-11-16

train: torchvision Faster R-CNN (ResNet-50 FPN v2, COCO weights; BSD licence), random 1024 px crops of the
       full-resolution photos. Outside the zones of interest and inside "ignore" boxes (elements whose state is
       unknown) the crop is painted grey, then the built elements are pasted back: the network never learns
       from places whose truth is not known.
eval:  box-level precision / recall per class on the test survey (IoU >= 0.5), grey areas excluded.
vote:  the photo layer of the fact: every element of the model that is visible on a test photo gets one vote
       per photo (detected there or not). Over all photos: built (detected on >= 60 % of >= 3 views), absent
       (<= 15 %), else unsure. Compared with the 3D fact, and counted where the 3D fact is unknown.
Writes work/photos/model.pt, work/photos/eval_<date>.json, work/photos/votes_<date>.json.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou, nms

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "work" / "photos"
CLASSES = ["foundation", "pedestal", "column"]
CROP = 1024
STRIDE = 896
GREY = 124
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
# Labels too small, too far or too hidden to be recognised are not taught and not scored: they become "ignore".
# Measured on 16.11 with the first model: recall 0-15 % for boxes under 40 px or beyond 120 m, 60-82 % for
# boxes over 64 px at 60-90 m. Every element is seen on many photos, so it is still counted from the near ones.
MIN_SIDE = 32         # px, the shorter side of the box on the full photo
MAX_DIST = 110.0      # m from the camera
MIN_VIS = 0.35        # share of the element's sample points visible (an unoccluded solid shows ~0.4-0.6)


def hard(b):
    side = min(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1])
    return side < MIN_SIDE or b["dist"] > MAX_DIST or b["vis"] < MIN_VIS


def load_photos(dates, clean=True):
    out = []
    for d in dates:
        L = json.loads((DIR / d / "labels.json").read_text(encoding="utf-8"))
        for p in L["photos"]:
            if p.get("pose_ok") and p.get("boxes"):
                p["date"] = d
                if clean:
                    for b in p["boxes"]:
                        if b["label"] == "positive" and hard(b):
                            b["label"] = "ignore"
                            b["hard"] = True
                out.append(p)
    return out


_CACHE = {}


def photo_arrays(p):
    """Full photo and its zone mask at full resolution (the last photo is cached: sliding windows reuse it)."""
    if _CACHE.get("key") != p["photo"]:
        im = Image.open(p["photo"]).convert("RGB")
        m = Image.open(DIR / p["date"] / "masks" / (Path(p["photo"]).stem + ".png")).resize(im.size, Image.NEAREST)
        _CACHE.update(key=p["photo"], im=np.asarray(im), m=np.asarray(m) > 0)
    return _CACHE["im"], _CACHE["m"]


def collate(b):
    return tuple(zip(*b))


def masked_crop(p, x0, y0, size=CROP):
    """The crop with unknown places painted grey; boxes (positive) in crop pixels, labels 1..n."""
    im, mf = photo_arrays(p)
    a = im[y0:y0 + size, x0:x0 + size].copy()
    orig = a.copy()
    m = mf[y0:y0 + size, x0:x0 + size]
    a[~m] = GREY
    boxes, labels = [], []
    for b in p["boxes"]:
        bx = np.array(b["box"], float) - [x0, y0, x0, y0]
        if bx[2] <= 0 or bx[3] <= 0 or bx[0] >= size or bx[1] >= size:
            continue
        c = np.clip(bx, 0, size).astype(int)
        if b["label"] == "ignore":
            a[c[1]:c[3], c[0]:c[2]] = GREY
    for b in p["boxes"]:
        if b["label"] != "positive":
            continue
        bx = np.array(b["box"], float) - [x0, y0, x0, y0]
        c = np.clip(bx, 0, size)
        full = (bx[2] - bx[0]) * (bx[3] - bx[1])
        if (c[2] - c[0]) * (c[3] - c[1]) < 0.5 * full or c[2] - c[0] < 6 or c[3] - c[1] < 6:
            continue                       # cut by the crop edge: neither taught nor greyed
        ci = c.astype(int)
        a[ci[1]:ci[3], ci[0]:ci[2]] = orig[ci[1]:ci[3], ci[0]:ci[2]]
        boxes.append(c)
        labels.append(CLASSES.index(b["cls"]) + 1)
    return a, np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64), m


class Crops(torch.utils.data.Dataset):
    """Random crops centred on the labelled part of each photo."""
    def __init__(self, photos, n):
        self.photos, self.n = photos, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(i * 7919 + int(time.time()))
        p = rng.choice(self.photos)
        pos = [b["box"] for b in p["boxes"] if b["label"] == "positive"]
        if pos and rng.random() < 0.8:
            b = rng.choice(pos)
            cx, cy = (b[0] + b[2]) / 2 + rng.uniform(-400, 400), (b[1] + b[3]) / 2 + rng.uniform(-400, 400)
        else:
            cx, cy = rng.uniform(0, 4032), rng.uniform(0, 3024)
        x0 = int(np.clip(cx - CROP / 2, 0, 4032 - CROP))
        y0 = int(np.clip(cy - CROP / 2, 0, 3024 - CROP))
        a, boxes, labels, _ = masked_crop(p, x0, y0)
        if rng.random() < 0.5:
            a = a[:, ::-1].copy()
            boxes = boxes.copy()
            boxes[:, [0, 2]] = CROP - boxes[:, [2, 0]]
        img = torch.from_numpy(a).permute(2, 0, 1).float() / 255
        return img, dict(boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels))


def make_model(weights=True):
    m = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT" if weights else None, min_size=CROP, max_size=CROP,
                                   box_detections_per_img=300)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, len(CLASSES) + 1)
    # Small objects (column heads from 100 m are ~15 px): anchors from 16 px instead of 32. Same number of
    # anchors per place, so the pretrained RPN head still fits.
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    m.rpn.anchor_generator = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    return m


# ---------------------------------------------------------------- train
def train(dates, epochs, per_epoch):
    photos = load_photos(dates)
    print(f"{len(photos)} labelled photos from {dates}", flush=True)
    model = make_model().to(DEV)
    dl = torch.utils.data.DataLoader(Crops(photos, per_epoch), batch_size=2, shuffle=False, num_workers=4,
                                     collate_fn=collate, persistent_workers=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        tot, n, skipped = Counter(), 0, 0
        for imgs, tg in dl:
            imgs = [i.to(DEV) for i in imgs]
            tg = [{k: v.to(DEV) for k, v in t.items()} for t in tg]
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(imgs, tg)
                s = sum(loss.values())
                opt.zero_grad()
                scaler.scale(s).backward()
                scaler.step(opt)
                scaler.update()
            except torch.OutOfMemoryError:
                # A crop with hundreds of elements (box x anchor matrix) or another GPU user: skip this step.
                opt.zero_grad()
                del imgs, tg
                torch.cuda.empty_cache()
                skipped += 1
                sched.step()
                continue
            sched.step()
            tot.update({k: float(v) for k, v in loss.items()})
            n += 1
        print(f"epoch {ep + 1}/{epochs}  loss " + "  ".join(f"{k.replace('loss_', '')} {v / n:.3f}" for k, v in tot.items())
              + f"  skipped (GPU memory) {skipped}  {time.time() - t0:.0f}s", flush=True)
        torch.save(dict(state=model.state_dict(), classes=CLASSES, train=dates), DIR / "model.pt")
    print("saved", DIR / "model.pt")


# ---------------------------------------------------------------- detect on a whole photo
def load_model():
    ck = torch.load(DIR / "model.pt", map_location=DEV, weights_only=False)
    m = make_model(weights=False)
    m.load_state_dict(ck["state"])
    return m.to(DEV).eval()


@torch.no_grad()
def detect_photo(model, p, score=0.5):
    """Detections over the labelled part of a photo (sliding window), in full-photo pixels."""
    im, m = photo_arrays(p)
    H, W = im.shape[:2]
    sy = sx = 1.0
    B, S, L = [], [], []
    xs = list(range(0, W - CROP, STRIDE)) + [W - CROP]
    ys = list(range(0, H - CROP, STRIDE)) + [H - CROP]
    for y0 in ys:
        for x0 in xs:
            if not m[int(y0 / sy):int((y0 + CROP) / sy), int(x0 / sx):int((x0 + CROP) / sx)].any():
                continue
            a, _, _, _ = masked_crop(p, x0, y0)
            out = model([torch.from_numpy(a).permute(2, 0, 1).float().div(255).to(DEV)])[0]
            k = out["scores"] >= score
            b = out["boxes"][k].cpu()
            # drop boxes cut by an inner window edge: the neighbouring window sees them whole
            inner = ((b[:, 0] > 4) | (x0 == 0)) & ((b[:, 2] < CROP - 4) | (x0 == W - CROP)) & \
                    ((b[:, 1] > 4) | (y0 == 0)) & ((b[:, 3] < CROP - 4) | (y0 == H - CROP))
            B.append(b[inner] + torch.tensor([x0, y0, x0, y0]))
            S.append(out["scores"][k].cpu()[inner])
            L.append(out["labels"][k].cpu()[inner])
    if not B:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.long)
    B, S, L = torch.cat(B), torch.cat(S), torch.cat(L)
    # 0.3, not 0.5: the same column found by two windows gave two boxes overlapping ~0.4 (counted twice)
    keep = torchvision.ops.batched_nms(B, S, L, 0.3)
    return B[keep], S[keep], L[keep]


def ignore_area(p):
    """Boxes of places whose truth is unknown (ignore) - detections there are not counted either way."""
    return torch.tensor([b["box"] for b in p["boxes"] if b["label"] == "ignore"], dtype=torch.float32).reshape(-1, 4)


def evaluate(date, every):
    model = load_model()
    photos = load_photos([date])[::every]
    stats = {c: Counter() for c in CLASSES}
    t0 = time.time()
    for k, p in enumerate(photos):
        B, S, L = detect_photo(model, p)
        ign = ignore_area(p)
        for ci, c in enumerate(CLASSES, 1):
            gt = torch.tensor([b["box"] for b in p["boxes"] if b["label"] == "positive" and b["cls"] == c],
                              dtype=torch.float32).reshape(-1, 4)
            det = B[L == ci]
            matched_gt = torch.zeros(len(gt), dtype=torch.bool)
            fp = 0
            if len(det):
                iou = box_iou(det, gt) if len(gt) else torch.zeros((len(det), 0))
                for i in torch.argsort(S[L == ci], descending=True):
                    j = int(iou[i].argmax()) if iou.shape[1] else -1
                    if j >= 0 and iou[i, j] >= 0.5 and not matched_gt[j]:
                        matched_gt[j] = True
                    elif len(ign) and float(box_iou(det[i:i + 1], ign).max()) > 0.3:
                        continue                                  # on an unknown element: not counted
                    else:
                        fp += 1
            stats[c].update(tp=int(matched_gt.sum()), fn=int((~matched_gt).sum()), fp=fp)
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(photos)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for c, s in stats.items():
        pr = s["tp"] / max(1, s["tp"] + s["fp"])
        rc = s["tp"] / max(1, s["tp"] + s["fn"])
        res[c] = dict(**s, precision=round(pr, 4), recall=round(rc, 4))
        print(f"{c:11s} TP {s['tp']:6d}  FP {s['fp']:5d}  FN {s['fn']:6d}   precision {pr:.1%}  recall {rc:.1%}")
    (DIR / f"eval_{date}.json").write_text(json.dumps(dict(date=date, photos=len(photos), classes=res), indent=1))


# ---------------------------------------------------------------- photo votes per element
def vote(date, every):
    model = load_model()
    photos = load_photos([date])[::every]
    votes = defaultdict(lambda: [0, 0])          # element id -> [views, detected]
    meta = {}
    t0 = time.time()
    for k, p in enumerate(photos):
        B, S, L = detect_photo(model, p)
        for b in p["boxes"]:
            if hard(b):              # too small / far / hidden on this photo: no vote either way
                continue
            ci = CLASSES.index(b["cls"]) + 1
            bx = torch.tensor([b["box"]], dtype=torch.float32)
            det = B[L == ci]
            hit = len(det) and float(box_iou(bx, det).max()) >= 0.4
            v = votes[b["id"]]
            v[0] += 1
            v[1] += int(bool(hit))
            meta[b["id"]] = (b["cls"], b["state"], b["obj"])
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(photos)} {time.time() - t0:.0f}s", flush=True)
    out, cmp = {}, defaultdict(Counter)
    for i, (n, d) in votes.items():
        cls, st3d, obj = meta[i]
        share = d / n
        ph = "unsure"
        if n >= 3 and share >= 0.6:
            ph = "built"
        elif n >= 3 and share <= 0.15:
            ph = "absent"
        out[i] = dict(cls=cls, obj=obj, views=n, detected=d, share=round(share, 3), photo=ph, fact3d=st3d)
        cmp[cls][(st3d, ph)] += 1
    print("\nphoto vote vs 3D fact (rows: 3D, cols: photo)")
    for cls, c in cmp.items():
        print(f"  {cls}")
        for s3 in ("built", "absent", "unknown", "conflict"):
            row = {ph: c[(s3, ph)] for ph in ("built", "absent", "unsure")}
            if sum(row.values()):
                print(f"    3D {s3:8s}  photo built {row['built']:5d}  absent {row['absent']:5d}  unsure {row['unsure']:5d}")
    (DIR / f"votes_{date}.json").write_text(json.dumps(dict(date=date, photos=len(photos), elements=out), indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "vote"])
    ap.add_argument("--train", nargs="*", default=["2026-11-01", "2026-11-04", "2026-11-07", "2026-11-11"])
    ap.add_argument("--test", default="2026-11-16")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-epoch", type=int, default=1500)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.train, a.epochs, a.per_epoch)
    elif a.cmd == "eval":
        evaluate(a.test, a.every)
    else:
        vote(a.test, a.every)


if __name__ == "__main__":
    main()
