"""Training / evaluation helpers for the NEU defect model (used by the notebook and the CLI).

CLI:  python train_neu.py --epochs 80            -> model.pth, training_history.json
Data: prepared/{train,val,test}.npz and prepared/norm.json (from prepare_dataset.py)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from model_neu import Net
from neu_preprocess import CLASSES, normalize

PREPARED = "prepared"


def load_split(name, prepared=PREPARED):
    d = np.load(os.path.join(prepared, f"{name}.npz"))
    with open(os.path.join(prepared, "norm.json")) as f:
        n = json.load(f)
    x = normalize(d["x"], n["mean"], n["std"])  # same math as the FPGA input path
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(d["y"])


def augment(x, max_shift=4):
    """Random flips, small shift and gain/offset jitter on a normalized batch (N,1,H,W)."""
    n = x.shape[0]
    flip_h = torch.rand(n) < 0.5
    flip_v = torch.rand(n) < 0.5
    x = torch.where(flip_h.view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(-1, 1, 1, 1), x.flip(2), x)
    dx, dy = np.random.randint(-max_shift, max_shift + 1, size=2)
    x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
    gain = 1.0 + 0.1 * (torch.rand(n, 1, 1, 1) * 2 - 1)
    offset = 0.1 * (torch.rand(n, 1, 1, 1) * 2 - 1)
    return x * gain + offset


@torch.no_grad()
def evaluate(model, x, y, batch=256):
    model.eval()
    preds, loss = [], 0.0
    for i in range(0, len(x), batch):
        lg = model.logits(x[i:i + batch])
        loss += F.cross_entropy(lg, y[i:i + batch], reduction="sum").item()
        preds.append(lg.argmax(1))
    preds = torch.cat(preds)
    return loss / len(x), (preds == y).float().mean().item(), preds


def fit(model, train, val, epochs=40, lr=2e-3, batch=32, seed=1, out="model.pth", log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, ytr = train
    xva, yva = val
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = F.cross_entropy(model.logits(augment(xtr[idx])), ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        vl, va, _ = evaluate(model, xva, yva)
        hist["train_loss"].append(tot / len(xtr))
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if va >= best:  # keep the best checkpoint on the validation set
            best = va
            torch.save(model.state_dict(), out)
        log(f"epoch {ep:3d}  train_loss {tot / len(xtr):.4f}  val_loss {vl:.4f}  val_acc {va:.4f}")
    return hist, best


def confusion(y_true, y_pred, n=len(CLASSES)):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        m[t, p] += 1
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--fc-hidden", type=int, default=64)
    ap.add_argument("--out", default="model.pth")
    a = ap.parse_args()

    model = Net(base=a.base, fc_hidden=a.fc_hidden)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    hist, best = fit(model, load_split("train"), load_split("val"), a.epochs, a.lr, out=a.out)
    model.load_state_dict(torch.load(a.out))
    xte, yte = load_split("test")
    tl, ta, pred = evaluate(model, xte, yte)
    print(f"best val acc {best:.4f} | TEST loss {tl:.4f} acc {ta:.4f}")
    print("confusion matrix (rows = true, cols = predicted):")
    print(CLASSES)
    print(confusion(yte, pred))
    hist["test_acc"] = ta
    with open("training_history.json", "w") as f:
        json.dump(hist, f)
