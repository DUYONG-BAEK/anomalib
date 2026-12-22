# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Visualization of SuperADD predictions, as produced by anomalib's ``ImageVisualizer``."""

from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from .item_visualizer import visualize_image_item

# Defaults of anomalib's ``ImageVisualizer``.
DEFAULT_FIELDS = ["image", "gt_mask"]
DEFAULT_OVERLAY_FIELDS = [("image", ["anomaly_map"]), ("image", ["pred_mask"])]
DEFAULT_FIELD_SIZE = (256, 256)


def visualize_prediction(
    image_path: str | Path,
    anomaly_map: torch.Tensor,
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor | None = None,
) -> Image.Image | None:
    """Render one post-processed prediction like anomalib's default visualizer.

    Panels: input image, ground-truth mask (if given), image + anomaly heatmap,
    image + predicted mask contour.

    Args:
        image_path: Path of the original image.
        anomaly_map: Normalized anomaly map ``(H, W)`` in ``[0, 1]`` (output of
            :class:`~superadd.post_processor.SuperADDPostProcessor`).
        pred_mask: Boolean predicted mask ``(H, W)``.
        gt_mask: Optional ground-truth mask ``(H, W)``.

    Returns:
        Image.Image | None: The visualization grid.
    """
    item = SimpleNamespace(
        image_path=str(image_path),
        anomaly_map=anomaly_map.detach().cpu(),
        pred_mask=pred_mask.detach().cpu().bool(),
        gt_mask=None if gt_mask is None else gt_mask.detach().cpu().bool(),
    )
    return visualize_image_item(
        item,
        fields=DEFAULT_FIELDS,
        overlay_fields=DEFAULT_OVERLAY_FIELDS,
        field_size=DEFAULT_FIELD_SIZE,
    )


__all__ = ["visualize_image_item", "visualize_prediction"]
