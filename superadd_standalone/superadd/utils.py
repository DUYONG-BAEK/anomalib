# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pre-processing and thresholding used by anomalib's SuperADD Lightning module.

- :func:`build_transform` matches ``SuperADD.configure_pre_processor``.
- :func:`percentile_threshold` matches the threshold calculation in
  ``SuperADDPostProcessor`` (percentile of normal validation scores * factor).
"""

import torch
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(
    image_size: tuple[int, int] = (448, 448),
    center_crop_size: tuple[int, int] | None = None,
) -> v2.Compose:
    """Build the SuperADD input transform for a PIL image or uint8 tensor.

    Args:
        image_size: ``(height, width)`` to resize to. Each side must be at
            least ``patch_size`` of the model.
        center_crop_size: Optional ``(height, width)`` center crop after resizing.

    Returns:
        v2.Compose: Transform producing a normalized float tensor ``(3, h, w)``.
    """
    if center_crop_size is not None and (center_crop_size[0] > image_size[0] or center_crop_size[1] > image_size[1]):
        msg = f"Center crop size {center_crop_size} cannot be larger than image size {image_size}."
        raise ValueError(msg)

    transforms = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize(image_size, antialias=True),
    ]
    if center_crop_size is not None:
        transforms.append(v2.CenterCrop(center_crop_size))
    transforms.append(v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return v2.Compose(transforms)


def percentile_threshold(scores: torch.Tensor, percentile: float = 95.0, factor: float = 1.0) -> float:
    """Return ``percentile(scores) * factor``.

    Compute it on the outputs of *normal* validation images. The original
    SuperADD defaults are ``percentile=95, factor=1.421`` for anomaly map
    pixels and ``percentile=95, factor=1.0`` for image scores.

    Args:
        scores: Scores of normal images (any shape; flattened). ``torch.quantile``
            accepts at most 16M elements, so subsample pixel scores first.
        percentile: Percentile in ``[0, 100]``.
        factor: Multiplicative factor applied to the percentile.

    Returns:
        float: The threshold.
    """
    return float(torch.quantile(scores.flatten().float(), percentile / 100.0) * factor)
