# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Evaluation metrics used by anomalib for SuperADD.

anomalib's default evaluator for every model computes:

- ``image_AUROC``: ``pred_score`` vs. ``gt_label``
- ``image_F1Score``: ``pred_label`` vs. ``gt_label``
- ``pixel_AUROC``: ``anomaly_map`` vs. ``gt_mask`` (only if masks are given)
- ``pixel_F1Score``: ``pred_mask`` vs. ``gt_mask`` (only if masks are given)

on the *post-processed* predictions. ``AUROC`` is copied from
``anomalib/metrics/auroc.py`` (without the plotting); ``F1Score`` is
``torchmetrics.classification.BinaryF1Score``, as in anomalib.
"""

import torch
from torchmetrics.classification import BinaryF1Score
from torchmetrics.classification.roc import BinaryROC
from torchmetrics.utilities.compute import auc

from .components import InferenceBatch


class AUROC(BinaryROC):
    """Area under the ROC curve (anomalib's ``_AUROC``)."""

    def compute(self) -> torch.Tensor:
        """First compute ROC curve, then compute area under the curve."""
        fpr, tpr, _thresholds = super().compute()
        return auc(fpr, tpr, reorder=True)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update state with flattened predictions and targets."""
        super().update(preds.flatten(), target.flatten())


class Evaluator:
    """anomalib's default image- and pixel-level AUROC and F1 metrics.

    Example:
        >>> evaluator = Evaluator()
        >>> for images, gt_labels, gt_masks in test_batches:
        ...     evaluator.update(post_processor(model(images)), gt_labels, gt_masks)
        >>> evaluator.compute()
        {'image_AUROC': ..., 'image_F1Score': ..., 'pixel_AUROC': ..., 'pixel_F1Score': ...}
    """

    def __init__(self) -> None:
        self.image_auroc = AUROC()
        self.image_f1 = BinaryF1Score()
        self.pixel_auroc = AUROC()
        self.pixel_f1 = BinaryF1Score()
        self._has_masks = False

    def update(
        self,
        predictions: InferenceBatch,
        gt_label: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
    ) -> None:
        """Add one batch.

        Args:
            predictions: Output of :class:`~superadd.post_processor.SuperADDPostProcessor`.
            gt_label: ``(B,)`` ground-truth labels, ``1`` = anomalous.
            gt_mask: Optional ``(B, H, W)`` ground-truth masks at the anomaly map size.
        """
        gt_label = gt_label.int().cpu()
        self.image_auroc.update(predictions.pred_score.cpu(), gt_label)
        self.image_f1.update(predictions.pred_label.int().cpu(), gt_label)
        if gt_mask is not None:
            gt_mask = gt_mask.int().cpu()
            self.pixel_auroc.update(predictions.anomaly_map.cpu(), gt_mask)
            self.pixel_f1.update(predictions.pred_mask.int().cpu().flatten(), gt_mask.flatten())
            self._has_masks = True

    def compute(self) -> dict[str, float]:
        """Return the metric values."""
        results = {
            "image_AUROC": self.image_auroc.compute().item(),
            "image_F1Score": self.image_f1.compute().item(),
        }
        if self._has_masks:
            results["pixel_AUROC"] = self.pixel_auroc.compute().item()
            results["pixel_F1Score"] = self.pixel_f1.compute().item()
        return results
