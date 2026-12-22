# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Train SuperADD on normal images, then predict, visualize and evaluate test images.

The test folder follows the MVTec AD layout: images in a ``good`` subfolder are
normal, all others anomalous. Ground-truth masks (optional, ``--mask-dir``) are
looked up as ``<mask-dir>/<subfolder>/<image stem>_mask.png``. Images inside
``--mask-dir`` are not used as test images, so the mask folder may lie inside
the test folder (as ``test_public/ground_truth`` does in MVTec AD 2).

Example (one MVTec AD 2 category):
    python example.py --train-dir can/train/good --val-dir can/validation/good \
        --test-dir can/test_public --mask-dir can/test_public/ground_truth --scale 0.625 --output results
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from superadd import Evaluator, SuperADDModel, SuperADDPostProcessor, build_transform, visualize_prediction
from torchvision.transforms import v2

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    """Return all image files below ``folder``, sorted."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def batches(paths: list[Path], transform, batch_size: int):  # noqa: ANN001, ANN201
    """Yield ``(paths, image_batch)`` tuples."""
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        yield chunk, torch.stack([transform(Image.open(p).convert("RGB")) for p in chunk])


def load_gt_mask(path: Path, test_dir: Path, mask_dir: Path, size: tuple[int, int]) -> torch.Tensor:
    """Load the ground-truth mask of ``path`` resized to ``size``; all zeros for normal images."""
    relative = path.relative_to(test_dir)
    if relative.parts[0] == "good":
        return torch.zeros(size, dtype=torch.int)
    mask = Image.open(mask_dir / relative.parent / f"{path.stem}_mask.png").convert("L")
    mask = v2.functional.resize(v2.functional.to_image(mask), list(size), interpolation=v2.InterpolationMode.NEAREST)
    return (mask[0] > 0).int()


def fit(
    model: SuperADDModel,
    post_processor: SuperADDPostProcessor,
    train_paths: list[Path],
    val_paths: list[Path],
    train_transform: v2.Compose,
    transform: v2.Compose,
    batch_size: int,
    device: torch.device,
) -> None:
    """Build the memory bank from training images, then calibrate the post-processor on validation images."""
    # 1) Training: collect features of normal images, then build the memory bank.
    model.train()
    for _, images in batches(train_paths, train_transform, batch_size):
        model(images.to(device))
    model.subsample_embedding()
    model.eval()

    # 2) Calibration on normal validation images: thresholds and normalization statistics.
    for _, images in batches(val_paths, transform, batch_size):
        post_processor.update(model(images.to(device)))
    post_processor.compute()


def main() -> None:
    """Train, calibrate, predict, visualize, evaluate and save the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path, help="Normal (good) training images. Not used with --checkpoint.")
    parser.add_argument("--val-dir", type=Path, help="Normal validation images for calibration. Defaults to train.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Test images (MVTec AD layout).")
    parser.add_argument("--mask-dir", type=Path, help="Ground-truth masks; enables pixel metrics.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--backbone", default="vit_huge_plus_patch16_dinov3")
    parser.add_argument("--image-size", type=int, nargs=2, default=[448, 448], metavar=("H", "W"))
    parser.add_argument(
        "--scale",
        type=float,
        help="Instead of --image-size: resize by this factor, keeping the aspect ratio of the first training "
        "image (rounded to a multiple of the backbone patch size). The paper uses 0.625 on MVTec AD 2.",
    )
    parser.add_argument("--patch-size", type=int, default=448)
    parser.add_argument("--patch-overlap", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--fp16-features",
        action="store_true",
        help="Keep training features in float16 on the CPU (half the RAM; distances stay float32).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--brightness",
        type=float,
        default=0.0,
        help="Random brightness augmentation of the training images by a factor in [1 - b, 1 + b], as anomalib's "
        "SuperADD README recommends (paper: 0.2). Validation and test images are not augmented.",
    )
    parser.add_argument("--seed", type=int, help="Seed for reproducible subsampling, sampling and augmentation.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="superadd_checkpoint.pt of an earlier run: skip training and calibration and only test. The backbone, "
        "patch and image size settings stored in it replace the command-line values.",
    )
    args = parser.parse_args()
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        for key, value in checkpoint["config"].items():
            setattr(args, key, value)
        args.scale = None  # image_size in the checkpoint already has the scale applied
    elif args.train_dir is None:
        parser.error("--train-dir is required unless --checkpoint is given.")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    train_paths = list_images(args.train_dir) if checkpoint is None else []
    test_paths = list_images(args.test_dir)
    if args.mask_dir is not None:
        mask_dir = args.mask_dir.resolve()
        test_paths = [p for p in test_paths if not p.resolve().is_relative_to(mask_dir)]

    device = torch.device(args.device)
    model = SuperADDModel(
        backbone=args.backbone,
        patch_size=args.patch_size,
        patch_overlap=args.patch_overlap,
        fp16_embedding_store=args.fp16_features,
    ).to(device)

    image_size = tuple(args.image_size)
    if args.scale is not None:
        step = model.backbone.model_patch_size
        width, height = Image.open(train_paths[0]).size
        image_size = tuple(max(step, round(side * args.scale / step) * step) for side in (height, width))
    if min(image_size) < args.patch_size:
        parser.error(f"image size {image_size} must be at least --patch-size {args.patch_size} on each side.")
    print(f"image_size (H, W) = {image_size}")
    transform = build_transform(image_size)
    train_transform = transform
    if args.brightness > 0:
        brightness = (1 - args.brightness, 1 + args.brightness)
        train_transform = build_transform(image_size, augmentations=v2.ColorJitter(brightness=brightness))
    post_processor = SuperADDPostProcessor().to(device)
    evaluator = Evaluator()

    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"], strict=False)  # memory bank only
            model.eval()
            post_processor.load_state_dict(checkpoint["post_processor"])
        else:
            val_paths = list_images(args.val_dir or args.train_dir)
            fit(model, post_processor, train_paths, val_paths, train_transform, transform, args.batch_size, device)
            config = {
                "backbone": args.backbone,
                "patch_size": args.patch_size,
                "patch_overlap": args.patch_overlap,
                "image_size": list(image_size),
            }
            torch.save(
                {
                    "model": {"memory_bank": model.memory_bank.cpu()},
                    "post_processor": post_processor.state_dict(),
                    "config": config,
                },
                args.output / "superadd_checkpoint.pt",
            )

        # 3) Test: post-process, visualize and evaluate each image.
        with (args.output / "scores.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "pred_score", "pred_label", "gt_label"])
            for paths, images in batches(test_paths, transform, args.batch_size):
                result = post_processor(model(images.to(device)))
                gt_label = torch.tensor([int(p.relative_to(args.test_dir).parts[0] != "good") for p in paths])
                gt_mask = None
                if args.mask_dir is not None:
                    gt_mask = torch.stack([load_gt_mask(p, args.test_dir, args.mask_dir, image_size) for p in paths])
                evaluator.update(result, gt_label, gt_mask)

                for i, path in enumerate(paths):
                    score, label = result.pred_score[i].item(), int(result.pred_label[i])
                    writer.writerow([str(path), f"{score:.6f}", label, int(gt_label[i])])
                    image = visualize_prediction(
                        path,
                        result.anomaly_map[i],
                        result.pred_mask[i],
                        None if gt_mask is None else gt_mask[i],
                    )
                    out_path = args.output / "images" / path.relative_to(args.test_dir)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(out_path.with_suffix(".png"))

    metrics = evaluator.compute()
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
