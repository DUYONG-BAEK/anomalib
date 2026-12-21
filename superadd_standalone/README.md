# SuperADD (standalone)

SuperADD from anomalib (`src/anomalib/models/image/super_add`), extracted so it
runs as plain PyTorch, with no anomalib or Lightning installed.

Paper: [SuperADD](https://arxiv.org/abs/2605.14808). Original code:
[LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD). License: Apache-2.0
(same as anomalib).

## Contents

| File                      | Taken from (anomalib)                                                                                                                                          |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `superadd/torch_model.py` | `models/image/super_add/torch_model.py`, unchanged except for its imports                                                                                      |
| `superadd/components.py`  | `InferenceBatch` (`data/dataclasses/torch/base.py`), `DynamicBufferMixin` (`models/components/base/dynamic_buffer.py`), `GaussianBlur2d` (`models/components/filters/blur.py`) |
| `superadd/utils.py`       | Pre-processing of `SuperADD.configure_pre_processor` and the threshold rule of `SuperADDPostProcessor`                                                         |
| `example.py`              | Training, thresholding and inference loop (replaces Lightning and `Engine`)                                                                                    |

Given the same backbone weights and seed, `SuperADDModel` here gives exactly
the same memory bank, scores and anomaly maps as anomalib's.

## Setup

```bash
uv venv && uv pip install -r requirements.txt
```

The DINOv3 weights are downloaded from the Hugging Face Hub by `timm` on first
use.

## Usage

```bash
uv run python example.py --train-dir data/train/good --val-dir data/validation/good --test-dir data/test --output results
```

This writes `results/scores.csv` (image score and label), `results/masks/*.png`
(binary anomaly masks) and `results/superadd_checkpoint.pt` (memory bank and
thresholds).

Run `python example.py --help` for the backbone, image size and patch options.

### In your own code

```python
import torch
from superadd import SuperADDModel, build_transform, percentile_threshold

model = SuperADDModel(backbone="vit_huge_plus_patch16_dinov3").cuda()
transform = build_transform((448, 448))  # PIL image -> normalized tensor

with torch.no_grad():
    model.train()
    for images in train_batches:          # normal images only, (B, 3, H, W)
        model(images.cuda())              # collects features
    model.subsample_embedding()           # builds the memory bank (only once)

    model.eval()
    out = model(test_images.cuda())       # InferenceBatch
    out.pred_score                        # (B,)       image score
    out.anomaly_map                       # (B, H, W)  pixel scores
```

To reload a saved memory bank into a new model:

```python
ckpt = torch.load("results/superadd_checkpoint.pt")
model = SuperADDModel(backbone="vit_huge_plus_patch16_dinov3")
model.load_state_dict({"memory_bank": ckpt["memory_bank"]}, strict=False)
model.eval()
```

## Differences from anomalib

- **Thresholds:** raw scores are compared with the thresholds directly.
  anomalib also min-max normalizes scores to `[0, 1]` (threshold at 0.5), so
  the labels are the same but the score values differ.
- **Not included:** metrics (AUROC, F1, etc.), visualization, ONNX/OpenVINO
  export and the `anomalib train` CLI.

## Notes (from the anomalib README)

- Each side of the input image must be at least `patch_size`. `patch_size` and
  `patch_overlap` must be multiples of the backbone's patch size (16).
- To match the paper: scale MVTec AD 2 images by 0.625 while keeping the aspect
  ratio, and use `patch_size=640` and `patch_overlap=128`. This uses a lot of
  memory. The authors also use brightness augmentation in `[0.8, 1.2]`.
- The paper's reported results include extra post-processing that is not
  implemented here: morphological closing with several thresholds and filling
  of closed regions, and downscaling the maps by 4 for evaluation.
