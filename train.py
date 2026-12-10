import argparse
import copy
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models as tvm
from torchvision import transforms
from transformers import EfficientNetForImageClassification

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path, overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        print("[warn] MPS not available, falling back to CPU")
        return torch.device("cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _norm(name):
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _find_dir(parent, name):
    if not parent.is_dir():
        return None
    for child in parent.iterdir():
        if child.is_dir() and _norm(child.name) == _norm(name):
            return child
    return None


def _asset_split_dir(root, split, asset):

    d = _find_dir(root / split, asset)
    if d is None:
        d = _find_dir(_find_dir(root, asset) or root / "__missing__", split)
    return d


def collect_samples(root, split, assets, required=True):
    """Return a list of (path, asset, class) for the configured assets/classes."""
    samples = []
    for asset, classes in assets.items():
        asset_dir = _asset_split_dir(root, split, asset)
        if asset_dir is None:
            if required:
                print(f"[warn] no '{split}' folder for asset '{asset}' "
                      f"(tried {root / split / asset} and {root / asset / split})")
            continue
        on_disk = {_norm(d.name) for d in asset_dir.iterdir() if d.is_dir()}
        unknown = on_disk - {_norm(c) for c in classes}
        if unknown:
            print(f"[warn] {asset_dir}: ignoring class folders not in config: {sorted(unknown)}")
        for cls in classes:
            cls_dir = _find_dir(asset_dir, cls)
            if cls_dir is None:
                print(f"[warn] {asset_dir}: no folder for class '{cls}'")
                continue
            for p in sorted(cls_dir.rglob("*")):
                if p.suffix.lower() in IMAGE_EXTS:
                    samples.append((p, asset, cls))
    return samples


def stratified_split(samples, labels, fraction, seed, stratify):
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    if not stratify:
        rng.shuffle(idx)
        n_val = int(round(len(idx) * fraction))
        val_idx = set(idx[:n_val])
    else:
        by_label = {}
        for i, y in enumerate(labels):
            by_label.setdefault(y, []).append(i)
        val_idx = set()
        for group in by_label.values():
            rng.shuffle(group)
            n_val = max(1, int(round(len(group) * fraction))) if len(group) > 1 else 0
            val_idx.update(group[:n_val])
    train = [samples[i] for i in idx if i not in val_idx]
    val = [samples[i] for i in idx if i in val_idx]
    return train, val


class ImageListDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items  # list of (path, label, asset)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        with Image.open(path) as img:
            img = img.convert("RGB")
        return self.transform(img), label, i


def build_transforms(cfg):
    pre, aug = cfg["preprocessing"], cfg["augmentation"]
    size = pre["image_size"]
    normalize = transforms.Normalize(pre["mean"], pre["std"])

    t = aug.get("train", {})
    train_tf = []
    rrc = t.get("random_resized_crop")
    if rrc:
        train_tf.append(transforms.RandomResizedCrop(
            size, scale=tuple(rrc.get("scale", (0.08, 1.0))),
            ratio=tuple(rrc.get("ratio", (0.75, 1.333)))))
    else:
        train_tf.append(transforms.Resize((size, size)))
    if t.get("horizontal_flip", 0) > 0:
        train_tf.append(transforms.RandomHorizontalFlip(t["horizontal_flip"]))
    if t.get("vertical_flip", 0) > 0:
        train_tf.append(transforms.RandomVerticalFlip(t["vertical_flip"]))
    if t.get("rotation_degrees", 0) > 0:
        train_tf.append(transforms.RandomRotation(t["rotation_degrees"]))
    if t.get("color_jitter"):
        train_tf.append(transforms.ColorJitter(**t["color_jitter"]))
    train_tf += [transforms.ToTensor(), normalize]

    e = aug.get("eval", {})
    eval_tf = [
        transforms.Resize(e.get("resize", size)),
        transforms.CenterCrop(e.get("center_crop", size)),
        transforms.ToTensor(),
        normalize,
    ]
    return transforms.Compose(train_tf), transforms.Compose(eval_tf)


def discover_assets(cfg):
    d = cfg["data"]
    root, split = Path(d["root"]), d["train_split"]
    if not root.is_dir():
        raise FileNotFoundError(f"data.root does not exist: {root.resolve()}")
    candidates = {}
    split_first = _find_dir(root, split)
    if split_first is not None:                      
        for a in split_first.iterdir():
            if a.is_dir():
                candidates[a.name] = a
    else:                                            
        for a in root.iterdir():
            sd = _find_dir(a, split) if a.is_dir() else None
            if sd is not None:
                candidates[a.name] = sd
    assets = {}
    for asset, sdir in sorted(candidates.items()):
        classes = sorted(c.name for c in sdir.iterdir()
                         if c.is_dir() and any(p.suffix.lower() in IMAGE_EXTS for p in c.rglob("*")))
        if classes:
            assets[_norm(asset)] = [_norm(c) for c in classes]
    if not assets:
        found = sorted(c.name for c in root.iterdir() if c.is_dir())
        raise FileNotFoundError(
            f"Could not discover any <asset>/{split}/<class>/ (or {split}/<asset>/<class>/) image "
            f"folders in {root.resolve()}. Folders found there: {found}")
    print("[info] Discovered assets/classes from disk:")
    for a, cs in assets.items():
        print(f"    {a}: {cs}")
    return assets


def build_tasks(cfg):
    """Return a list of tasks: (task_name, {asset: [classes]})."""
    assets = cfg["data"]["assets"]
    mode = cfg["data"].get("mode", "single_model")
    if mode == "single_model":
        return [("all_assets", assets)]
    if mode == "per_asset":
        return [(a, {a: c}) for a, c in assets.items()]
    raise ValueError(f"Unknown data.mode: {mode}")


def label_names_for(task_assets, multi_asset):
    names = []
    for asset, classes in task_assets.items():
        for cls in classes:
            names.append(f"{asset}/{cls}" if multi_asset else cls)
    return names


def load_splits(cfg, task_assets, class_names, multi_asset):
    d = cfg["data"]
    root = Path(d["root"])
    to_label = {name: i for i, name in enumerate(class_names)}

    def label_items(raw):
        out = []
        for path, asset, cls in raw:
            name = f"{asset}/{cls}" if multi_asset else cls
            out.append((path, to_label[name], asset))
        return out

    if not root.is_dir():
        raise FileNotFoundError(f"data.root does not exist: {root.resolve()}")
    train_raw = collect_samples(root, d["train_split"], task_assets)
    if not train_raw:
        found = sorted(c.name for c in root.iterdir() if c.is_dir())
        raise FileNotFoundError(
            f"No training images found in {root.resolve()} (looked for "
            f"{d['train_split']}/<asset>/<class>/ and <asset>/{d['train_split']}/<class>/). "
            f"Folders found there: {found}")

    val_raw = collect_samples(root, d["val_split"], task_assets, required=False) if d.get("val_split") else []

    train_items = label_items(train_raw)
    if val_raw:
        val_items = label_items(val_raw)
    else:
        print(f"[info] No validation split configured/found; holding out "
              f"{d.get('val_fraction', 0.15):.0%} of train for validation")
        train_items, val_items = stratified_split(
            train_items, [y for _, y, _ in train_items],
            d.get("val_fraction", 0.15), cfg["experiment"]["seed"], d.get("stratify", True))

    test_raw = collect_samples(root, d["test_split"], task_assets, required=False) if d.get("test_split") else []
    test_items = label_items(test_raw)
    return train_items, val_items, test_items


# --------------------------------------------------------------------------- #
# Model / optimisation
# --------------------------------------------------------------------------- #
ARCHS = ("efficientnet", "densenet121")


class ImageClassifier(nn.Module):
    """One interface for every architecture: forward(x) -> logits, a pretrained
    backbone and a newly initialised classification head, and save()/load()."""

    def __init__(self, arch, class_names, dropout=0.3, pretrained=True, hf_model=None):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"Unknown model.arch '{arch}'; choose from {ARCHS}")
        self.arch, self.class_names, self.dropout = arch, list(class_names), dropout
        n = len(self.class_names)
        if arch == "efficientnet":
            self.net = hf_model or EfficientNetForImageClassification.from_pretrained(
                pretrained,
                num_labels=n,
                id2label=dict(enumerate(self.class_names)),
                label2id={c: i for i, c in enumerate(self.class_names)},
                ignore_mismatched_sizes=True,     # replace the 1000-class ImageNet head
                dropout_rate=dropout,
            )
        elif arch == "densenet121":
            self.net = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            self.net.classifier = nn.Sequential(nn.Dropout(dropout),
                                                nn.Linear(self.net.classifier.in_features, n))

    def forward(self, x):
        return self.net(pixel_values=x).logits if self.arch == "efficientnet" else self.net(x)

    def head(self):
        return self.net.classifier   # the final layer is called "classifier" in both architectures

    def head_parameters(self):
        return list(self.head().parameters())

    def backbone_parameters(self):
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.net.parameters() if id(p) not in head_ids]

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.arch == "efficientnet":
            self.net.save_pretrained(path)
        else:
            torch.save(self.net.state_dict(), path / "model.pt")
        with open(path / "classifier.json", "w") as f:
            json.dump({"arch": self.arch, "class_names": self.class_names, "dropout": self.dropout}, f, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta_file = path / "classifier.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
        else:  # checkpoint saved by the earlier EfficientNet-only version of this script
            hf_cfg = json.loads((path / "config.json").read_text())
            names = [hf_cfg["id2label"][str(i)] for i in range(len(hf_cfg["id2label"]))]
            meta = {"arch": "efficientnet", "class_names": names, "dropout": hf_cfg.get("dropout_rate", 0.3)}
        if meta["arch"] == "efficientnet":
            return cls("efficientnet", meta["class_names"], meta["dropout"],
                       hf_model=EfficientNetForImageClassification.from_pretrained(path))
        model = cls(meta["arch"], meta["class_names"], meta["dropout"], pretrained=False)
        model.net.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        return model


def model_arch(cfg):
    m = cfg["model"]
    if m.get("arch"):
        return m["arch"]
    return "efficientnet"   # configs written before model.arch existed


def build_model(cfg, class_names):
    m = cfg["model"]
    n = len(class_names)
    if m.get("num_classes", "auto") not in ("auto", None) and int(m["num_classes"]) != n:
        raise ValueError(f"model.num_classes={m['num_classes']} but config defines {n} classes")
    pretrained = m.get("pretrained", True)
    if pretrained in (None, False, "none"):
        pretrained = False
    arch = model_arch(cfg)
    if arch == "efficientnet" and not isinstance(pretrained, str):
        raise ValueError("model.pretrained must name a Hugging Face checkpoint for EfficientNet")
    return ImageClassifier(arch, class_names, dropout=m.get("dropout", 0.3), pretrained=pretrained)


def set_backbone_trainable(model, trainable):
    for p in model.backbone_parameters():
        p.requires_grad = trainable


def build_optimizer(cfg, model):
    o = cfg["training"]["optimizer"]
    lr = float(o["lr"])
    groups = [
        {"params": model.backbone_parameters(), "lr": lr * float(o.get("backbone_lr_mult", 1.0))},
        {"params": model.head_parameters(), "lr": lr},
    ]
    name = o.get("name", "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=float(o.get("weight_decay", 0.0)),
                                 betas=tuple(o.get("betas", (0.9, 0.999))))
    if name == "sgd":
        return torch.optim.SGD(groups, momentum=float(o.get("momentum", 0.9)),
                               weight_decay=float(o.get("weight_decay", 0.0)), nesterov=True)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(cfg, optimizer, steps_per_epoch):
    s = cfg["training"].get("scheduler", {}) or {}
    name = s.get("name", "cosine")
    total = cfg["training"]["epochs"] * steps_per_epoch
    warmup = int(s.get("warmup_epochs", 0) * steps_per_epoch)
    base_lr = float(cfg["training"]["optimizer"]["lr"])
    min_ratio = float(s.get("min_lr", 0.0)) / base_lr

    def factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        if name == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    if name not in ("cosine", "constant"):
        raise ValueError(f"Unknown scheduler: {name}")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def class_counts(items, n):
    c = Counter(y for _, y, _ in items)
    return np.array([c.get(i, 0) for i in range(n)], dtype=np.float64)


def build_loss(cfg, counts, device):
    l = cfg["training"]["loss"]
    weight = None
    if l.get("class_weights") == "balanced":
        w = np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0)
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=float(l.get("label_smoothing", 0.0)))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, class_names):
    n = len(class_names)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(n), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n), where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(1, len(y_true))),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            c: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_pred, idxs, probs = [], [], [], []
    for x, y, i in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        total_loss += loss.item() * len(y)
        n += len(y)
        p = logits.float().softmax(-1)
        y_true += y.tolist()
        y_pred += p.argmax(-1).tolist()
        probs.append(p.cpu().numpy())
        idxs += i.tolist()
    probs = np.concatenate(probs) if probs else np.zeros((0, 0))
    return total_loss / max(1, n), y_true, y_pred, idxs, probs


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def make_loader(items, transform, cfg, train, sampler=None):
    return DataLoader(
        ImageListDataset(items, transform),
        batch_size=cfg["training"]["batch_size"],
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=cfg["experiment"].get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
        drop_last=train and len(items) > cfg["training"]["batch_size"],
        persistent_workers=cfg["experiment"].get("num_workers", 4) > 0,
    )


def run_task(cfg, task_name, task_assets, multi_asset, device, out_dir, eval_only=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    class_names = label_names_for(task_assets, multi_asset)
    saved_model = None
    if eval_only:
        if not (out_dir / "best").exists():
            raise FileNotFoundError(f"--eval-only needs a saved model in {out_dir / 'best'}")
        saved_model = ImageClassifier.load(out_dir / "best")
        if sorted(saved_model.class_names) != sorted(class_names):
            raise ValueError(f"Saved model classes {saved_model.class_names} don't match the data's {class_names}")
        class_names = saved_model.class_names   # keep the label order the model was trained with
    n_cls = len(class_names)

    train_items, val_items, test_items = load_splits(cfg, task_assets, class_names, multi_asset)
    counts = class_counts(train_items, n_cls)
    print(f"\n=== Task: {task_name} | {n_cls} classes | "
          f"train {len(train_items)} / val {len(val_items)} / test {len(test_items)}")
    for name, c in zip(class_names, counts):
        print(f"    {name:<45s} {int(c):>6d} train images")
    if (counts == 0).any():
        print("[warn] some classes have no training images")

    train_tf, eval_tf = build_transforms(cfg)
    sampler = None
    if tcfg.get("sampler", "random") == "weighted":
        w = 1.0 / np.maximum(counts, 1)
        sample_w = [w[y] for _, y, _ in train_items]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(train_items), replacement=True)
    train_loader = make_loader(train_items, train_tf, cfg, train=True, sampler=sampler)
    val_loader = make_loader(val_items, eval_tf, cfg, train=False)

    criterion = build_loss(cfg, counts, device)
    if eval_only:
        model = saved_model
    else:
        model = build_model(cfg, class_names).to(device)
        optimizer = build_optimizer(cfg, model)
        scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    amp = bool(tcfg.get("mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ck = cfg.get("checkpoint", {})
    monitor = ck.get("monitor", "val_macro_f1")
    mode = ck.get("mode", "max")
    es = tcfg.get("early_stopping", {}) or {}
    patience = es.get("patience")
    freeze_epochs = int(cfg["model"].get("freeze_epochs", 0))
    always_frozen = bool(cfg["model"].get("freeze_backbone", False))
    log_every = cfg.get("logging", {}).get("log_every_n_steps", 20)

    best_score = -math.inf if mode == "max" else math.inf
    best_epoch, bad_epochs = -1, 0
    history = []
    if eval_only and (out_dir / "metrics.json").exists():
        old = json.loads((out_dir / "metrics.json").read_text())
        best_epoch, best_score = old.get("best_epoch", -1), old.get(f"best_{monitor}", best_score)

    for epoch in range(1, 0 if eval_only else tcfg["epochs"] + 1):
        set_backbone_trainable(model, not (always_frozen or epoch <= freeze_epochs))
        model.train()
        t0, run_loss, seen, correct = time.time(), 0.0, 0, 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            if tcfg.get("grad_clip_norm"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            run_loss += loss.item() * len(y)
            seen += len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            if step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {run_loss / seen:.4f} lr {scheduler.get_last_lr()[-1]:.2e}")

        val_loss, yt, yp, _, _ = evaluate(model, val_loader, criterion, device, amp)
        vm = compute_metrics(yt, yp, class_names)
        row = {
            "epoch": epoch,
            "train_loss": run_loss / max(1, seen),
            "train_acc": correct / max(1, seen),
            "val_loss": val_loss,
            "val_accuracy": vm["accuracy"],
            "val_balanced_accuracy": vm["balanced_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "lr": scheduler.get_last_lr()[-1],
            "time_s": time.time() - t0,
        }
        history.append(row)
        print(f"epoch {epoch:3d} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | "
              f"val loss {val_loss:.4f} acc {vm['accuracy']:.3f} bal_acc {vm['balanced_accuracy']:.3f} "
              f"macro_f1 {vm['macro_f1']:.3f} | {row['time_s']:.0f}s")

        score = row[monitor]
        improved = score > best_score if mode == "max" else score < best_score
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            if ck.get("save_best", True):
                model.save(out_dir / "best")
        else:
            bad_epochs += 1
        if ck.get("save_last", True):
            model.save(out_dir / "last")

        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

        if patience and bad_epochs >= patience:
            print(f"Early stopping: no {monitor} improvement for {patience} epochs")
            break

    if not eval_only:
        print(f"Best {monitor} = {best_score:.4f} at epoch {best_epoch}")

    # ---- Final evaluation with the best checkpoint ---- #
    if eval_only:
        model = model.to(device)
    elif ck.get("save_best", True) and (out_dir / "best").exists():
        model = ImageClassifier.load(out_dir / "best").to(device)
        if model.class_names != class_names:
            raise ValueError(f"Saved model classes {model.class_names} don't match the data's {class_names}")
    results = {"task": task_name, "arch": model.arch, "class_names": class_names,
               "best_epoch": best_epoch, f"best_{monitor}": best_score}
    eval_sets = {"val": val_items}
    if test_items:
        eval_sets["test"] = test_items
    for split, items in eval_sets.items():
        loader = make_loader(items, eval_tf, cfg, train=False)
        loss, yt, yp, idxs, probs = evaluate(model, loader, criterion, device, amp)
        m = compute_metrics(yt, yp, class_names)
        m["loss"] = loss
        if cfg.get("evaluation", {}).get("report_per_asset", False) and multi_asset:
            per_asset = {}
            assets_of = [items[i][2] for i in idxs]
            for asset in task_assets:
                sel = [k for k, a in enumerate(assets_of) if a == asset]
                if sel:
                    sub = compute_metrics([yt[k] for k in sel], [yp[k] for k in sel], class_names)
                    per_asset[asset] = {k: sub[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
                    per_asset[asset]["n"] = len(sel)
            m["per_asset"] = per_asset
        results[split] = m
        print(f"[{split}] acc {m['accuracy']:.4f} | bal_acc {m['balanced_accuracy']:.4f} | "
              f"macro_f1 {m['macro_f1']:.4f}")

        if cfg.get("logging", {}).get("save_predictions", False):

            with open(out_dir / f"predictions_{split}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "asset", "true", "pred", "confidence"] + [f"p_{c}" for c in class_names])
                for k, i in enumerate(idxs):
                    path, _, asset = items[i]
                    w.writerow([str(path), asset, class_names[yt[k]], class_names[yp[k]],
                                f"{probs[k].max():.6f}"] + [f"{v:.6f}" for v in probs[k]])

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/EffectiveNet.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. training.epochs=5")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training: reload <output_dir>/best and re-run the final evaluation "
                         "(e.g. to add probability columns to an older run's predictions)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if cfg["data"].get("assets") in ("auto", None):
        cfg["data"]["assets"] = discover_assets(cfg)
    exp = cfg["experiment"]
    set_seed(exp["seed"], exp.get("deterministic", False))
    device = resolve_device(exp.get("device", "cuda"))

    out_root = Path(exp["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        with open(out_root / "config_resolved.yaml", "w") as f:
            yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)

    tasks = build_tasks(cfg)
    multi_asset = cfg["data"].get("mode", "single_model") == "single_model"
    summary = {}
    for name, task_assets in tasks:
        out_dir = out_root if len(tasks) == 1 else out_root / name
        res = run_task(cfg, name, task_assets, multi_asset, device, out_dir, eval_only=args.eval_only)
        summary[name] = {s: {k: res[s][k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
                         for s in ("val", "test") if s in res}

    with open(out_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
