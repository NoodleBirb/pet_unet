"""Evaluate the best U-Net weights on the official Oxford-IIIT Pet test split."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pet_dataset import PetDataset
from unet import UNet


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
REPORT = ROOT / "evaluation"
CLASSES = ("Pet", "Background", "Boundary")
COLORS = ("#249658", "#151921", "#ffd34e")
METRICS = ("Precision", "Recall", "IoU", "Dice")


def ratio(numerator, denominator):
    # An absent class with no predictions has undefined overlap.
    return np.divide(numerator, denominator,
                     out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator != 0)


def scores(matrix):
    """Rows are ground truth, columns are predictions. Supports batches of matrices."""
    tp = matrix.diagonal(axis1=-2, axis2=-1)
    actual = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    return np.stack([
        ratio(tp, predicted),
        ratio(tp, actual),
        ratio(tp, actual + predicted - tp),
        ratio(2 * tp, actual + predicted),
    ], axis=-1)


@torch.inference_mode()
def evaluate(model, dataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    matrices = []
    loss_sum = 0.0
    # Keep the exact predictions for the example plots, one byte per pixel.
    predictions = np.empty((len(dataset), dataset.resize_height, dataset.resize_width),
                           dtype=np.uint8)
    for step, (images, targets) in enumerate(loader, start=1):
        logits = model(images)
        losses = F.cross_entropy(logits, targets, reduction="none")
        loss_sum += losses.sum(dtype=torch.float64).item()
        predicted = logits.argmax(dim=1)
        start = len(matrices)
        predictions[start:start + len(images)] = predicted.numpy()
        # Encode each (target, prediction) pair as a cell index from 0 to 8.
        for cells in (targets * 3 + predicted).flatten(1):
            matrices.append(torch.bincount(cells, minlength=9).reshape(3, 3))
        if step % 100 == 0 or step == len(loader):
            print(f"Evaluated {len(matrices):,} / {len(dataset):,} photos")

    if not np.isfinite(loss_sum):
        raise ValueError("Non-finite test loss. Check the model outputs.")
    return torch.stack(matrices).numpy(), loss_sum / predictions.size, predictions


def write_csv(name, header, rows):
    with (REPORT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def save_plot(fig, name):
    fig.savefig(REPORT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(matrix):
    fractions = ratio(matrix, matrix.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="Actual class", title="Test pixels by actual class")
    for (i, j), value in np.ndenumerate(fractions):
        ax.text(j, i, f"{matrix[i, j]:,}\n{value:.1%}", ha="center", va="center",
                color="white" if value > 0.55 else "black")
    save_plot(fig, "confusion.png")


def plot_losses():
    path = MODELS / "training_log.csv"
    if not path.exists():
        print("No training log found. Skipping loss curves.")
        return
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epochs = [int(r["Epoch"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for key in ("Training Loss", "Validation Loss"):
        ax.plot(epochs, [float(r[key]) for r in rows], marker=".", label=key)
    ax.set(xlabel="Epoch", ylabel="Mean cross-entropy", title="Logged training and validation loss")
    ax.legend()
    ax.grid(alpha=0.2)
    save_plot(fig, "loss_curves.png")


def plot_examples(dataset, predictions, pet_iou, ranked):
    worst = ranked[pet_iou[ranked] == pet_iou[ranked[0]]]
    print(f"Lowest pet IoU ({pet_iou[worst[0]]:.2%}):",
          ", ".join(dataset.image_names[i] for i in worst))
    # Preserve test split order on ties. Bound the figure size for weak checkpoints.
    examples = [("Best", ranked[-1]), ("Median", ranked[len(ranked) // 2])]
    examples.extend(("Worst", i) for i in worst[:4])
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3 * len(examples) + 1))
    cmap = ListedColormap(COLORS)
    error_colors = ("#151921", "#249658", "#e35449", "#5089ed")
    for ax, title in zip(axes[0], ("Photo", "Ground truth", "Prediction", "Pet errors")):
        ax.set_title(title)
    for row, (label, idx) in enumerate(examples):
        image, target = dataset[int(idx)]
        actual, predicted = target.numpy(), predictions[idx]
        axes[row, 0].imshow(image.permute(1, 2, 0).numpy())
        axes[row, 0].set_ylabel(f"{label} · {pet_iou[idx]:.1%} IoU\n{dataset.image_names[idx]}")
        for ax, mask in zip(axes[row, 1:3], (actual, predicted)):
            ax.imshow(mask, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        errors = np.select([(actual == 0) & (predicted == 0), predicted == 0, actual == 0],
                           [1, 2, 3], default=0)
        axes[row, 3].imshow(errors, cmap=ListedColormap(error_colors), vmin=0, vmax=3,
                            interpolation="nearest")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    labels = ("Pet", "Background", "Boundary", "Extra pet pixels", "Missed pet pixels")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip((*COLORS, *error_colors[2:]), labels)],
               loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_plot(fig, "examples.png")


def main():
    data = ROOT / "data"
    dataset = PetDataset(data / "images", data / "annotations" / "trimaps",
                         data / "annotations", split="test")
    model = UNet()
    model.load_state_dict(torch.load(MODELS / "best_unet.pth", weights_only=True,
                                     map_location="cpu"))
    matrices, loss, predictions = evaluate(model, dataset)
    matrix = matrices.sum(axis=0)
    per_class = scores(matrix)
    pet_iou = scores(matrices)[:, 0, 2]
    ranked = np.argsort(pet_iou, kind="stable")
    ranked = ranked[np.isfinite(pet_iou[ranked])]
    if not len(ranked):
        raise ValueError("No images with defined pet IoU.")
    REPORT.mkdir(exist_ok=True)
    write_csv("confusion.csv", ["Actual / predicted", *CLASSES],
              ([label, *row] for label, row in zip(CLASSES, matrix)))
    write_csv("per_class.csv", ["Class", *METRICS],
              ([label, *row] for label, row in zip(CLASSES, per_class)))
    write_csv("pet_iou.csv", ["Image", "Pet IoU"],
              ([dataset.image_names[i], pet_iou[i]] for i in ranked))
    summary = {
        "Test images": len(dataset),
        "Mean cross-entropy": loss,
        "Pixel accuracy": matrix.trace() / matrix.sum(),
        "Macro IoU": np.nanmean(per_class[:, 2]),
        "Macro Dice": np.nanmean(per_class[:, 3]),
        "Mean per-image pet IoU": np.nanmean(pet_iou),
        "Images with defined pet IoU": len(ranked),
    }
    write_csv("summary.csv", ["Metric", "Value"], summary.items())
    for key, value in summary.items():
        print(f"{key}: {value:.5f}" if isinstance(value, np.floating) else f"{key}: {value}")
    print(f"{'Class':<14}" + "".join(f"{m:>12}" for m in METRICS))
    for label, row in zip(CLASSES, per_class):
        print(f"{label:<14}" + "".join(f"{v:>12.2%}" for v in row))
    plot_confusion(matrix)
    plot_examples(dataset, predictions, pet_iou, ranked)
    plot_losses()
    print(f"Report saved to {REPORT}")


if __name__ == "__main__":
    main()
