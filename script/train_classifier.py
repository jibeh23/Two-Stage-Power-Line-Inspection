import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
SUP_DIR = ROOT / "data" / "supervised_fault_classification" / "defect_supervised"
OUT_DIR = ROOT / "outputs" / "classifier"
IMG_EXTS = {".jpg", ".jpeg", ".png"}

# same label harmonization as the starter notebook
LABEL_MAP = {
    "good": "good",
    "defect": "defect",
    "normal": "good",
    "corrosão": "rust",
    "rust": "rust",
    "missing-cap": "missing-cap",
    "bird-nest": "bird-nest",
}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def list_images(asset, split):
    rows = []
    split_dir = SUP_DIR / asset / split
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        label = LABEL_MAP.get(class_dir.name, class_dir.name)
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                rows.append((p, label))
    return rows


class CropDataset(Dataset):
    def __init__(self, rows, label_to_idx, tf):
        self.rows, self.label_to_idx, self.tf = rows, label_to_idx, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), self.label_to_idx[label]


def build_model(arch, n_classes, pretrained):
    if arch == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=w)
    else:
        raise ValueError(f"unknown arch {arch}")
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def run_epoch(model, loader, loss_fn, device, opt=None):
    train = opt is not None
    model.train(train)
    total, preds, ys = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(y)
            preds += out.argmax(1).tolist()
            ys += y.tolist()
    n = len(ys)
    return total / n, float(np.mean(np.array(preds) == np.array(ys))), f1_score(ys, preds, average="macro", zero_division=0), ys, preds


def train_asset(asset, args, device):
    train_rows, val_rows = list_images(asset, "train"), list_images(asset, "val")
    labels = sorted({l for _, l in train_rows} | {l for _, l in val_rows})
    label_to_idx = {l: i for i, l in enumerate(labels)}
    print(f"\n=== {asset} | classes {labels} | train {len(train_rows)} val {len(val_rows)}")

    s = args.img_size
    train_tf = transforms.Compose([
        transforms.Resize((s, s)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_dl = DataLoader(CropDataset(train_rows, label_to_idx, train_tf), batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(CropDataset(val_rows, label_to_idx, val_tf), batch_size=args.batch, num_workers=args.workers)

    # weight the loss by inverse class frequency so a rare class is not ignored
    counts = np.bincount([label_to_idx[l] for _, l in train_rows], minlength=len(labels))
    weights = torch.tensor(counts.sum() / (len(labels) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    torch.manual_seed(args.seed)
    model = build_model(args.arch, len(labels), not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    run = f"{args.arch}_{asset}"
    out = OUT_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_state = [], -1.0, None

    for epoch in range(1, args.epochs + 1):
        tl, ta, tf1, _, _ = run_epoch(model, train_dl, loss_fn, device, opt)
        vl, va, vf1, ys, ps = run_epoch(model, val_dl, loss_fn, device)
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, train_f1=tf1, val_loss=vl, val_acc=va, val_f1=vf1))
        print(f"epoch {epoch:2d} | train loss {tl:.3f} f1 {tf1:.3f} | val loss {vl:.3f} acc {va:.3f} f1 {vf1:.3f}")
        if vf1 > best_f1:
            best_f1, best_state, best_ys, best_ps = vf1, {k: v.cpu() for k, v in model.state_dict().items()}, ys, ps

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    torch.save({"state_dict": best_state, "labels": labels, "arch": args.arch, "img_size": s}, out / "best.pt")
    report = classification_report(best_ys, best_ps, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0)
    metrics = {
        "asset": asset, "arch": args.arch, "labels": labels,
        "best_val_macro_f1": best_f1,
        "per_class": {l: report[l] for l in labels},
        "confusion_matrix": confusion_matrix(best_ys, best_ps, labels=list(range(len(labels)))).tolist(),
        "n_train": len(train_rows), "n_val": len(val_rows),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"best val macro F1 {best_f1:.3f} -> {out}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet50"])
    ap.add_argument("--asset", default="all", help="asset folder name, or 'all'")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (offline testing only)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    assets = sorted(p.name for p in SUP_DIR.iterdir() if p.is_dir()) if args.asset == "all" else [args.asset]
    summary = [train_asset(a, args, device) for a in assets]
    print("\nSummary (best val macro F1):")
    for m in summary:
        print(f"  {m['asset']:35s} {m['best_val_macro_f1']:.3f}")


if __name__ == "__main__":
    main()