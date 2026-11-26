"""Antrenarea retelei.

Rulare:
    python src/train.py              # antrenare de la zero
    python src/train.py --resume     # continua din outputs/checkpoints/<model>_last.pt
    python src/train.py --resume --epochs 30   # continua si mareste numarul total de epoci
"""
import argparse
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from checkpoint import load_checkpoint, save_checkpoint
from config import CHECKPOINTS_DIR, EPOCHS, LR, MODEL_NAME, OUTPUTS_DIR, SEED, WEIGHT_DECAY
from dataset import get_loader
from model import build_model
from plots import plot_history


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """O trecere prin date. Cu optimizer -> antrenare, fara -> evaluare."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []

    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc="train" if training else "eval"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # Mixed precision (float16) pe GPU: mai rapid si mai putina memorie
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            preds += logits.argmax(1).tolist()
            targets += y.tolist()

    n = len(targets)
    acc = sum(p == t for p, t in zip(preds, targets)) / n
    f1 = f1_score(targets, preds, average="macro")
    return total_loss / n, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="continua din ultimul checkpoint")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="numarul total de epoci")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = get_loader("train"), get_loader("val")
    model = build_model(MODEL_NAME).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Cosine annealing: lr scade de la LR la 0 pe parcursul celor args.epochs epoci.
    # Formula depinde doar de epoca, deci la --resume cu mai multe epoci curba se adapteaza.
    cosine = lambda e: 0.5 * (1 + math.cos(math.pi * min(e, args.epochs) / args.epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    last_path = CHECKPOINTS_DIR / f"{MODEL_NAME}_last.pt"
    best_path = CHECKPOINTS_DIR / f"{MODEL_NAME}_best.pt"

    history = {k: [] for k in ["train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1", "lr"]}
    best_f1, start_epoch = 0.0, 1

    if args.resume:
        ckpt = load_checkpoint(last_path, model, optimizer, scheduler, scaler, device)
        start_epoch = ckpt["epoch"] + 1
        best_f1, history = ckpt["best_f1"], ckpt["history"]
        for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
            group["lr"] = base_lr * cosine(scheduler.last_epoch)
        print(f"Reluare din epoca {ckpt['epoch']} (best val F1 = {best_f1:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        for prefix, (loss, acc, f1) in [("train", tr), ("val", va)]:
            history[f"{prefix}_loss"].append(loss)
            history[f"{prefix}_acc"].append(acc)
            history[f"{prefix}_f1"].append(f1)
        history["lr"].append(lr)

        print(f"[{epoch:02d}/{args.epochs}] lr {lr:.2e} | "
              f"train loss {tr[0]:.4f} acc {tr[1]:.4f} f1 {tr[2]:.4f} | "
              f"val loss {va[0]:.4f} acc {va[1]:.4f} f1 {va[2]:.4f}")

        if va[2] > best_f1:
            best_f1 = va[2]
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_f1, history, SEED)
            print(f"  -> cel mai bun model salvat (val F1 = {best_f1:.4f})")

        # Checkpoint dupa fiecare epoca, ca antrenarea sa poata fi reluata oricand
        save_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_f1, history, SEED)
        with open(OUTPUTS_DIR / f"{MODEL_NAME}_history.json", "w") as f:
            json.dump(history, f, indent=2)
        plot_history(history, OUTPUTS_DIR / f"{MODEL_NAME}_curves.png")


if __name__ == "__main__":
    main()
