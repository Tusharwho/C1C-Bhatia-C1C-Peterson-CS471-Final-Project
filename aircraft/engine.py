"""Training, prediction and evaluation."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple-silicon GPU
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device):
    """Run ``model`` over ``loader``. Returns (true labels, predicted labels, class probabilities)."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(F.softmax(model(x.to(device)), dim=1).cpu())
        ys.append(torch.as_tensor(y))
    probs = torch.cat(ps).numpy()
    return torch.cat(ys).numpy(), probs.argmax(1), probs


def metrics(y, pred, prob=None, num_classes=None) -> dict:
    out = {"accuracy": accuracy_score(y, pred),
           "macro_F1": f1_score(y, pred, average="macro", zero_division=0)}
    n = num_classes or (prob.shape[1] if prob is not None else 0)
    if prob is not None and n > 5:   # top-5 is only meaningful with more than 5 classes
        out["top5"] = top_k_accuracy_score(y, prob, k=5, labels=range(n))
    elif prob is not None:
        out["top5"] = float("nan")
    return out


def train_model(model, train_loader, val_loader, epochs: int, lr: float, device, class_weights=None,
                name: str = "model", seed: int = 42, resume_path: Path | None = None, log=print):
    """Train with AdamW + one-cycle LR, keep the weights with the best *validation* macro-F1.

    The test set is never touched here. If ``resume_path`` is given, progress is saved after
    every epoch and an interrupted run picks up where it stopped.
    """
    from .config import set_seed

    set_seed(seed)
    model.to(device)
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=max(1, len(train_loader)))
    hist = {"train_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, start = -1.0, None, 1

    if resume_path is not None and Path(resume_path).exists():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        if st.get("epochs") == epochs:
            model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["sched"]); hist = st["hist"]; best_f1 = st["best_f1"]
            best_state = st["best_state"]; start = st["epoch"] + 1
            log(f"[{name}] resuming from epoch {start}")

    for ep in range(start, epochs + 1):
        model.train()
        t0, tot, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), torch.as_tensor(y).to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            tot += len(y)
        yv, pv, _ = predict(model, val_loader, device)
        va, vf = accuracy_score(yv, pv), f1_score(yv, pv, average="macro", zero_division=0)
        for k, v in zip(hist, [loss_sum / tot, correct / tot, va, vf]):
            hist[k].append(float(v))
        if vf > best_f1:
            best_f1 = vf
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"[{name}] epoch {ep:02d}/{epochs} | train loss {loss_sum / tot:.3f} acc {correct / tot:.3f} "
            f"| val acc {va:.3f} macro-F1 {vf:.3f} | {time.time() - t0:.0f}s")
        if resume_path is not None:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "sched": sched.state_dict(), "hist": hist, "best_f1": best_f1,
                        "best_state": best_state, "epoch": ep, "epochs": epochs}, resume_path)

    model.load_state_dict(best_state)
    if resume_path is not None and Path(resume_path).exists():
        Path(resume_path).unlink()  # finished: no need to keep the resume file
    log(f"[{name}] best validation macro-F1: {best_f1:.3f}")
    return model, hist


# --------------------------------------------------------------------------- linear probe (fast on CPU)
@torch.no_grad()
def extract_features(backbone, loader, device, log=print, desc="features"):
    """512-d ResNet features for every image in ``loader`` (backbone with fc removed)."""
    backbone.eval().to(device)
    feats, ys = [], []
    t0 = time.time()
    for i, (x, y) in enumerate(loader):
        feats.append(backbone(x.to(device)).cpu())
        ys.append(torch.as_tensor(y))
        if i % 50 == 0:
            log(f"  {desc}: batch {i + 1}/{len(loader)} ({time.time() - t0:.0f}s)")
    return torch.cat(feats), torch.cat(ys)


def train_linear_probe(model, train_loader, val_loader, device, class_weights=None, epochs: int = 60,
                       lr: float = 3e-3, seed: int = 42, log=print):
    """Transfer learning without fine-tuning: freeze the pretrained ResNet-18, train only its last layer.

    Features are computed once, so this runs in minutes on a laptop CPU (vs. hours for full
    fine-tuning). The resulting ``model`` is a normal ResNet-18 with a trained ``fc`` layer.
    """
    from .config import set_seed

    set_seed(seed)
    fc_linear = model.fc[-1]
    model.fc = nn.Identity()
    Xtr, ytr = extract_features(model, train_loader, device, log, "train features")
    Xva, yva = extract_features(model, val_loader, device, log, "val features")

    head = nn.Linear(Xtr.shape[1], fc_linear.out_features).to(device)
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr, ytr, Xva = Xtr.to(device), ytr.to(device), Xva.to(device)
    hist = {"train_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best = -1.0, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        loss_sum, correct = 0.0, 0
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]
            out = head(F.dropout(Xtr[idx], 0.3, training=True))
            loss = criterion(out, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(idx); correct += (out.argmax(1) == ytr[idx]).sum().item()
        sched.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xva).argmax(1).cpu().numpy()
        va = accuracy_score(yva.numpy(), pv); vf = f1_score(yva.numpy(), pv, average="macro", zero_division=0)
        for k, v in zip(hist, [loss_sum / len(Xtr), correct / len(Xtr), va, vf]):
            hist[k].append(float(v))
        if vf > best_f1:
            best_f1, best = vf, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            log(f"[linear-probe] epoch {ep:02d}/{epochs} | train loss {loss_sum / len(Xtr):.3f} "
                f"| val acc {va:.3f} macro-F1 {vf:.3f}")

    fc_linear.load_state_dict(best)
    model.fc = nn.Sequential(nn.Dropout(0.3), fc_linear)
    model.to(device).eval()
    log(f"[linear-probe] best validation macro-F1: {best_f1:.3f}")
    return model, hist
