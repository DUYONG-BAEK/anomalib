# Copyright (C) 2024-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prediction visualization (anomalib's ``visualize_image_item``).

Copied from ``anomalib/visualization/image/item_visualizer.py``. Changes: the
anomalib imports are replaced, ``item`` may be any object with the fields as
attributes (e.g. :class:`types.SimpleNamespace`) instead of an anomalib
``ImageItem``, ``convert_to_title_case`` is copied from ``anomalib/utils/path.py``
and the docstring examples were removed.
"""

import logging
import re
from typing import Any

from PIL import Image

from .functional import (
    add_text_to_image,
    create_image_grid,
    get_visualize_function,
    overlay_images,
)

logger = logging.getLogger(__name__)


def convert_to_title_case(text: str) -> str:
    """Convert snake_case, camelCase or PascalCase text to Title Case (from ``anomalib.utils.path``)."""
    if not isinstance(text, str):
        msg = "Input must be a string"
        raise TypeError(msg)

    # Handle snake_case
    text = text.replace("_", " ")

    # Handle camelCase and PascalCase
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)

    # Split the text into words, preserving punctuation
    words = re.findall(r"[\w']+|[.,!?;]", text)

    # Capitalize each word
    result = [word.capitalize() if word.isalpha() or "'" in word else word for word in words]

    # Join the words back together
    return " ".join(result)


DEFAULT_FIELDS_CONFIG = {
    "image": {},
    "gt_mask": {},
    "pred_mask": {},
    "anomaly_map": {"colormap": True, "normalize": False},
}

DEFAULT_OVERLAY_FIELDS_CONFIG = {
    "gt_mask": {"color": (255, 255, 255), "alpha": 1.0, "mode": "contour"},
    "pred_mask": {"color": (255, 0, 0), "alpha": 1.0, "mode": "contour"},
}

DEFAULT_TEXT_CONFIG = {
    "enable": True,
    "font": None,
    "size": None,
    "color": "white",
    "background": (0, 0, 0, 128),
}


def visualize_image_item(
    item: Any,  # noqa: ANN401
    fields: list[str] | None = None,
    overlay_fields: list[tuple[str, list[str]]] | None = None,
    field_size: tuple[int, int] = (256, 256),
    fields_config: dict[str, dict[str, Any]] = DEFAULT_FIELDS_CONFIG,
    overlay_fields_config: dict[str, dict[str, Any]] = DEFAULT_OVERLAY_FIELDS_CONFIG,
    text_config: dict[str, Any] = DEFAULT_TEXT_CONFIG,
) -> Image.Image | None:
    """Visualize specified fields of a prediction item with configurable options.

    This function creates visualizations for individual fields and overlays of an
    item. It supports customization of field visualization, overlay
    composition, and text annotations.

    Args:
        item: Object with ``image_path`` or ``image``, ``anomaly_map``, ``pred_mask``
            and/or ``gt_mask`` attributes (missing attributes are skipped).
        fields: A list of field names to visualize individually. If ``None``, no
            individual fields are visualized.
        overlay_fields: A list of tuples, each containing a base field and a list
            of fields to overlay on it. If ``None``, no overlays are created.
        field_size: A tuple ``(width, height)`` specifying the size of each
            visualized field.
        fields_config: A dictionary of field-specific visualization
            configurations.
        overlay_fields_config: A dictionary of overlay-specific configurations.
        text_config: A dictionary of text annotation configurations.

    Returns:
        A PIL ``Image`` containing the visualized fields and overlays, or
        ``None`` if no valid fields to visualize.

    Raises:
        AttributeError: If a specified field doesn't exist in the item.
        ValueError: If an invalid configuration is provided.

    Note:
        - The function preserves the order of fields as specified in the input.
        - If a field is not available in the item, it will be skipped
          without raising an error.
        - The function uses default configurations if not provided, which can be
          overridden by passing custom configurations.
        - For ``ImageItem``, the image is loaded from ``image_path``.
        - For ``NumpyImageItem``, the image is converted from the numpy array.
        - For mask visualization, the ``mode`` parameter in ``fields_config`` or
          ``overlay_fields_config`` determines how the mask is displayed:

          * ``'binary'``: Shows the mask as a black and white image
          * ``'contour'``: Displays only the contours of the mask
          * ``'fill'``: Fills the mask area with a specified color and
            transparency
    """
    fields_config = {**DEFAULT_FIELDS_CONFIG, **(fields_config or {})}
    overlay_fields_config = {**DEFAULT_OVERLAY_FIELDS_CONFIG, **(overlay_fields_config or {})}
    text_config = {**DEFAULT_TEXT_CONFIG, **(text_config or {})}
    add_text = text_config.pop("enable", True)

    all_fields = set(fields or [])
    all_fields.update(field for base, overlays in (overlay_fields or []) for field in [base, *overlays])

    field_images = {}
    output_images = []

    for field in all_fields:
        image: Image.Image | None = None
        if field == "image":
            # Prefer loading from image_path if available, else use image attribute
            image_path = getattr(item, "image_path", None)
            if image_path is not None:
                image = Image.open(image_path).convert("RGB")
            else:
                field_value = getattr(item, field, None)
                if field_value is not None:
                    image = get_visualize_function(field)(field_value, **fields_config.get(field, {}))
        else:
            # General case: use get_visualize_function for all other fields
            field_value = getattr(item, field, None)
            if field_value is not None:
                image = get_visualize_function(field)(field_value, **fields_config.get(field, {}))
        if image:
            field_images[field] = image.resize(field_size)

    for field in fields or []:
        if field in field_images:
            output_image = field_images[field].copy()
            if add_text:
                output_image = add_text_to_image(output_image, convert_to_title_case(field), **text_config)
            output_images.append(output_image)

    for base, overlays in overlay_fields or []:
        if base in field_images:
            base_image = field_images[base].copy()
            valid_overlays = [o for o in overlays if o in field_images]
            for overlay in valid_overlays:
                overlay_config = overlay_fields_config.get(overlay, {})
                overlay_value = getattr(item, overlay, None)
                if overlay_value is not None:
                    overlay_image = get_visualize_function(overlay)(overlay_value, **overlay_config)
                    base_image = overlay_images(base_image, overlay_image, alpha=overlay_config.get("alpha", 0.5))

            if valid_overlays and add_text:
                title = f"{convert_to_title_case(base)} + {'+'.join(convert_to_title_case(o) for o in valid_overlays)}"
                base_image = add_text_to_image(base_image, title, **text_config)
            output_images.append(base_image)

    return create_image_grid(output_images, nrow=len(output_images)) if output_images else None
