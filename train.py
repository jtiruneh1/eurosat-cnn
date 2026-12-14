"""Train the CNN and keep the weights with the best validation accuracy."""
import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from data import make_loaders
from model import EuroSATCNN


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen


def plot_history(rows, out):
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(epochs, [r[f"train_{key}"] for r in rows], label="train")
        ax.plot(epochs, [r[f"val_{key}"] for r in rows], label="validation")
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--subset", type=float, default=1.0, help="fraction of data, e.g. 0.1")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_dl, val_dl, _, classes, (mean, std) = make_loaders(
        batch_size=args.batch_size, workers=args.workers,
        subset=args.subset, seed=args.seed,
    )

    model = EuroSATCNN(len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl)
    )

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    best, rows = -1.0, []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer, scheduler)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        rows.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                         val_loss=va_loss, val_acc=va_acc))
        print(f"Epoch {epoch:3d} | train {tr_loss:.3f} / {tr_acc:.3f} "
              f"| val {va_loss:.3f} / {va_acc:.3f}")

        if va_acc > best:
            best = va_acc
            torch.save({"model": model.state_dict(), "classes": classes,
                        "mean": mean, "std": std, "seed": args.seed,
                        "subset": args.subset}, out / "best_model.pt")

        with open(out / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        plot_history(rows, out)

    print(f"Best validation accuracy: {best:.4f}")


if __name__ == "__main__":
    main()
