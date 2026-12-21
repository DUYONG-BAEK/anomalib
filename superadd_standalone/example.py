# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Train SuperADD on a folder of normal images and run it on test images.

Example:
    python example.py --train-dir data/train/good --val-dir data/validation/good \
        --test-dir data/test --output results
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from superadd import SuperADDModel, build_transform, percentile_threshold

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PIXEL_SAMPLES_PER_BATCH = 100_000  # same as SuperADDPostProcessor.samples_per_batch


def list_images(folder: Path) -> list[Path]:
    """Return all image files below ``folder``, sorted."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def batches(paths: list[Path], transform, batch_size: int):  # noqa: ANN001, ANN201
    """Yield ``(paths, image_batch)`` tuples."""
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        yield chunk, torch.stack([transform(Image.open(p).convert("RGB")) for p in chunk])


def main() -> None:
    """Train, calibrate thresholds, predict and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True, help="Normal (good) training images.")
    parser.add_argument("--val-dir", type=Path, help="Normal validation images for the threshold. Defaults to train.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Images to score.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--backbone", default="vit_huge_plus_patch16_dinov3")
    parser.add_argument("--image-size", type=int, nargs=2, default=[448, 448], metavar=("H", "W"))
    parser.add_argument("--patch-size", type=int, default=448)
    parser.add_argument("--patch-overlap", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    transform = build_transform(tuple(args.image_size))
    model = SuperADDModel(
        backbone=args.backbone,
        patch_size=args.patch_size,
        patch_overlap=args.patch_overlap,
    ).to(device)

    with torch.no_grad():
        # 1) Training: collect features of normal images, then build the memory bank.
        model.train()
        for _, images in batches(list_images(args.train_dir), transform, args.batch_size):
            model(images.to(device))
        model.subsample_embedding()
        model.eval()

        # 2) Thresholds from normal validation images (percentile * factor).
        image_scores, pixel_scores = [], []
        for _, images in batches(list_images(args.val_dir or args.train_dir), transform, args.batch_size):
            out = model(images.to(device))
            image_scores.append(out.pred_score.cpu())
            pixels = out.anomaly_map.flatten()
            if pixels.numel() > PIXEL_SAMPLES_PER_BATCH:
                pixels = pixels[torch.randint(pixels.numel(), (PIXEL_SAMPLES_PER_BATCH,), device=pixels.device)]
            pixel_scores.append(pixels.cpu())
        image_threshold = percentile_threshold(torch.cat(image_scores), 95.0, 1.0)
        pixel_threshold = percentile_threshold(torch.cat(pixel_scores), 95.0, 1.421)
        print(f"image_threshold={image_threshold:.6f} pixel_threshold={pixel_threshold:.6f}")

        args.output.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "memory_bank": model.memory_bank.cpu(),
                "image_threshold": image_threshold,
                "pixel_threshold": pixel_threshold,
            },
            args.output / "superadd_checkpoint.pt",
        )

        # 3) Inference: score, label and mask each test image.
        mask_dir = args.output / "masks"
        mask_dir.mkdir(exist_ok=True)
        with (args.output / "scores.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "score", "is_anomalous"])
            for paths, images in batches(list_images(args.test_dir), transform, args.batch_size):
                out = model(images.to(device))
                for path, score, anomaly_map in zip(paths, out.pred_score, out.anomaly_map, strict=True):
                    writer.writerow([str(path), f"{score.item():.6f}", bool(score > image_threshold)])
                    mask = ((anomaly_map > pixel_threshold).to(torch.uint8) * 255).cpu().numpy()
                    Image.fromarray(mask).save(mask_dir / f"{path.stem}.png")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
