"""Train a small CNN on CIFAR-10 and save logits for the validation, test and OOD sets.

CIFAR-10 train (50,000) is split once with a fixed seed into 45,000 for training and
5,000 for validation. The validation set is used only to fit the temperature and to
choose thresholds; the test set (10,000) is touched once, at the end.
OOD set: SVHN test (26,032 digit images), which the model never sees in training.

Usage: python src/train.py --epochs 15
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "results"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class SmallCNN(nn.Module):
    """Three conv blocks (64-128-256) with batch norm, then dropout and a linear layer."""

    def __init__(self, num_classes: int = 10, p_drop: float = 0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.dropout = nn.Dropout(p_drop)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.dropout(x))


def loaders(batch_size: int, seed: int):
    norm = transforms.Normalize(MEAN, STD)
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.ToTensor(), norm])

    train_full = datasets.CIFAR10(DATA, train=True, download=True, transform=train_tf)
    train_eval = datasets.CIFAR10(DATA, train=True, download=True, transform=eval_tf)
    test = datasets.CIFAR10(DATA, train=False, download=True, transform=eval_tf)
    ood = datasets.SVHN(DATA, split="test", download=True, transform=eval_tf)

    perm = np.random.default_rng(seed).permutation(len(train_full))
    val_idx, train_idx = perm[:5000], perm[5000:]
    kw = dict(batch_size=batch_size, num_workers=0)
    return (
        DataLoader(Subset(train_full, train_idx), shuffle=True, **kw),
        DataLoader(Subset(train_eval, val_idx), shuffle=False, **kw),
        DataLoader(test, shuffle=False, **kw),
        DataLoader(ood, shuffle=False, **kw),
    )


@torch.no_grad()
def collect(model, loader, mc_passes: int = 0):
    """Return logits (eval mode), labels, and optionally mean MC-dropout softmax."""
    model.eval()
    logits, labels, mc = [], [], []
    for x, y in loader:
        logits.append(model(x))
        labels.append(y)
        if mc_passes:
            model.dropout.train()  # dropout on, batch norm still in eval mode
            probs = torch.stack([F.softmax(model(x), 1) for _ in range(mc_passes)]).mean(0)
            model.dropout.eval()
            mc.append(probs)
    out = {"logits": torch.cat(logits).numpy(), "labels": torch.cat(labels).numpy()}
    if mc_passes:
        out["mc_probs"] = torch.cat(mc).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--mc-passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    CKPT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    train_dl, val_dl, test_dl, ood_dl = loaders(args.batch_size, args.seed)
    model = SmallCNN()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl))

    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in train_dl:
            opt.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        val = collect(model, val_dl)
        val_acc = float((val["logits"].argmax(1) == val["labels"]).mean())
        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_acc": correct / total, "val_acc": val_acc, "seconds": round(time.time() - t0, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)

    torch.save(model.state_dict(), CKPT / "smallcnn.pt")
    np.savez_compressed(
        OUT / "logits.npz",
        **{f"val_{k}": v for k, v in collect(model, val_dl, args.mc_passes).items()},
        **{f"test_{k}": v for k, v in collect(model, test_dl, args.mc_passes).items()},
        **{f"ood_{k}": v for k, v in collect(model, ood_dl, args.mc_passes).items()},
    )
    (OUT / "train_log.json").write_text(json.dumps({"args": vars(args), "epochs": log}, indent=1))
    print("saved", OUT / "logits.npz")


if __name__ == "__main__":
    main()
