"""Score the saved model on the held-out test set."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, cohen_kappa_score

from data import make_loaders
from model import EuroSATCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/best_model.pt")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)

    # Same seed and subset as training, so the test images were never trained on.
    _, _, test_dl, classes, _ = make_loaders(
        workers=args.workers, subset=ckpt["subset"], seed=ckpt["seed"],
        stats=(ckpt["mean"], ckpt["std"]),
    )

    model = EuroSATCNN(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_dl:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    labels = list(range(len(classes)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, digits=4, zero_division=0
    )
    report += f"\nCohen's kappa: {cohen_kappa_score(y_true, y_pred):.4f}\n"
    print(report)

    out = Path("outputs")
    (out / "test_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, display_labels=classes,
        normalize="true", values_format=".2f", xticks_rotation=45,
        cmap="Blues", ax=ax,
    )
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
