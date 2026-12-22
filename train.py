import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split

from pet_dataset import PetDataset
from unet import UNet


BEST = Path("models/best_unet.pth")
LATEST = Path("models/last_checkpoint.pth")
LOG = Path("models/training_log.csv")
HEADER = ["Epoch", "Training Loss", "Validation Loss", "Elapsed Time (seconds)"]
TOTAL_EPOCHS = 21  # Original epoch plus 20 more, including across restarts.


def save_atomic(state, path):
    # Keep the previous checkpoint intact if a write is interrupted.
    temp = path.with_suffix(".pth.tmp")
    torch.save(state, temp)
    temp.replace(path)


def log_epoch(row):
    # A restart can replay the last checkpoint if CSV writing was interrupted.
    rows = []
    if LOG.exists():
        with LOG.open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is not None and header != HEADER:
                raise ValueError(f"Unexpected CSV header in {LOG}")
            rows = [entry for entry in reader if entry]
    if rows:
        last = int(rows[-1][0])
        if last > row[0]:
            raise ValueError(f"{LOG} is ahead of the checkpoint. Check the run files.")
        if last == row[0]:
            return
    temp = LOG.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
        writer.writerow(row)
    temp.replace(LOG)


@torch.no_grad()
def validate(model, loader, loss_fn):
    model.eval()
    total = 0.0
    for images, masks in loader:
        total += loss_fn(model(images), masks).item() * images.size(0)
    return total / len(loader.dataset)


def main(total_epochs=TOTAL_EPOCHS):
    dataset = PetDataset()
    train_size = int(0.8 * len(dataset))
    train_data, val_data = random_split(
        dataset, [train_size, len(dataset) - train_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=4, shuffle=False)

    model = UNet(in_channels=3, out_channels=3)
    optimizer = Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    completed = 0
    best_loss = math.inf

    if LATEST.exists():
        state = torch.load(LATEST, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        completed = state["epoch"]
        best_loss = state["best_val_loss"]
        torch.set_rng_state(state["rng_state"])
        log_epoch(state["log_row"])
        if state["is_best"]:
            # Finish the export if interrupted after saving the latest checkpoint.
            save_atomic(model.state_dict(), BEST)
        print(f"Restored epoch {completed}, best validation loss: {best_loss:.6f}")
    elif LOG.exists() and LOG.stat().st_size:
        with LOG.open(newline="") as f:
            reader = csv.reader(f)
            if next(reader, None) != HEADER or any(reader):
                raise ValueError(f"Found {LOG} without {LATEST}. Check the run files before restarting.")

    if completed == 0 and BEST.exists():
        # This project's original checkpoint has epoch 1 weights only.
        model.load_state_dict(torch.load(BEST, map_location="cpu", weights_only=True))
        completed = 1
        best_loss = validate(model, val_loader, loss_fn)
        print(f"Loaded epoch 1 weights with fresh Adam. Validation loss: {best_loss:.6f}")

    if completed >= total_epochs:
        print(f"Already completed {completed} epochs. Target: {total_epochs}.")
        return

    for epoch in range(completed + 1, total_epochs + 1):
        start = time.perf_counter()
        model.train()
        total = 0.0
        for i, (images, masks) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {i}")
            loss.backward()
            optimizer.step()
            total += value * images.size(0)
            if i % 50 == 0:
                print(f"Epoch {epoch}/{total_epochs}, batch {i + 1}/{len(train_loader)}, loss: {value:.6f}")

        train_loss = total / len(train_loader.dataset)
        val_loss = validate(model, val_loader, loss_fn)
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        elapsed = time.perf_counter() - start
        row = [epoch, train_loss, val_loss, elapsed]
        improved = val_loss < best_loss
        best_loss = min(best_loss, val_loss)
        save_atomic({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_loss,
            "rng_state": torch.get_rng_state(),
            "log_row": row,
            "is_best": improved,
        }, LATEST)
        if improved:
            save_atomic(model.state_dict(), BEST)
            print(f"Saved best model to {BEST}")
        log_epoch(row)
        print(f"Epoch {epoch}/{total_epochs}, training loss: {train_loss:.6f}, "
              f"validation loss: {val_loss:.6f}, elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
