"""Export full-resolution pet cutouts from a trained three-class U-Net."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch


WEIGHTS = Path(__file__).resolve().parent / "models" / "best_unet.pth"
MODES = ("soft", "hard", "inclusive")


@torch.inference_mode()
def predict(photo, weights):
    from unet import UNet

    model = UNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    # Match PetDataset preprocessing without resizing the photo used for export.
    small = photo.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(np.array(small)).permute(2, 0, 1).float() / 255
    logits = model(rgb.unsqueeze(0))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("The model produced non-finite scores.")
    return logits.softmax(dim=0)


def alpha_mask(probabilities, size, mode):
    labels = probabilities.argmax(dim=0)
    pet = labels == 0
    boundary = labels == 2
    resample = Image.Resampling.NEAREST
    if mode == "hard":
        alpha = pet.float()
    elif mode == "inclusive":
        alpha = (pet | boundary).float()
    elif mode == "soft":
        # Treat the uncertain class as half opacity only in boundary regions.
        edge = probabilities[0] + 0.5 * probabilities[2]
        alpha = torch.where(boundary, edge, pet.float())
        resample = Image.Resampling.BILINEAR
    else:
        raise ValueError(f"Unknown mask mode: {mode}")
    pixels = (255 * alpha).round().byte().numpy()
    return Image.fromarray(pixels).resize(size, resample)


def export_cutouts(source, destination, mode, weights):
    if destination.suffix.lower() != ".png":
        raise ValueError("Choose a .png output filename.")
    outputs = {mode: destination}
    if mode == "all":
        outputs = {m: destination.with_name(f"{destination.stem}_{m}.png") for m in MODES}
    for path in outputs.values():
        if path.resolve() in (source.resolve(), weights.resolve()):
            raise ValueError("Output would overwrite the input or model.")
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    with Image.open(source) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
    probabilities = predict(photo, weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for name, path in outputs.items():
        alpha = alpha_mask(probabilities, photo.size, name)
        if alpha.getbbox() is None:
            print(f"Warning: {name} produced a fully transparent mask.")
        result = photo.copy()
        result.putalpha(alpha)
        with path.open("xb") as file:
            result.save(file, format="PNG")
        print(f"Saved {name} cutout to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source photograph")
    parser.add_argument("--output", type=Path, help="PNG path, default: <photo>_cutout.png")
    parser.add_argument("--mode", choices=(*MODES, "all"), default="soft",
                        help="Default: soft. Use all to compare three PNGs.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="U-Net state dictionary")
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.stem}_cutout.png")
    try:
        export_cutouts(args.input, output, args.mode, args.weights)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
