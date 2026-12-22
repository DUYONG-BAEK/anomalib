# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pre-processing of anomalib's SuperADD Lightning module.

:func:`build_transform` matches ``SuperADD.configure_pre_processor``, with
optional training augmentations applied where anomalib's datamodules apply
``train_augmentations``: to the ``[0, 1]`` image before resizing and
normalization.
"""

import torch
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(
    image_size: tuple[int, int] = (448, 448),
    center_crop_size: tuple[int, int] | None = None,
    augmentations: v2.Transform | None = None,
) -> v2.Compose:
    """Build the SuperADD input transform for a PIL image or uint8 tensor.

    Args:
        image_size: ``(height, width)`` to resize to. Each side must be at
            least ``patch_size`` of the model.
        center_crop_size: Optional ``(height, width)`` center crop after resizing.
        augmentations: Optional augmentation (e.g. ``v2.ColorJitter``) applied
            to the ``[0, 1]`` image before resizing. Use it for training images
            only.

    Returns:
        v2.Compose: Transform producing a normalized float tensor ``(3, h, w)``.
    """
    if center_crop_size is not None and (center_crop_size[0] > image_size[0] or center_crop_size[1] > image_size[1]):
        msg = f"Center crop size {center_crop_size} cannot be larger than image size {image_size}."
        raise ValueError(msg)

    transforms = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if augmentations is not None:
        transforms.append(augmentations)
    transforms.append(v2.Resize(image_size, antialias=True))
    if center_crop_size is not None:
        transforms.append(v2.CenterCrop(center_crop_size))
    transforms.append(v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return v2.Compose(transforms)
