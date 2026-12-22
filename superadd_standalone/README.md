# SuperADD (standalone)

SuperADD from anomalib (`src/anomalib/models/image/super_add`), extracted so it
runs as plain PyTorch, with no anomalib or Lightning installed.

Paper: [SuperADD](https://arxiv.org/abs/2605.14808). Original code:
[LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD). License: Apache-2.0
(same as anomalib).

## Contents

| File                            | Taken from (anomalib)                                                                                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `superadd/torch_model.py`       | `models/image/super_add/torch_model.py`, unchanged except for its imports and the optional `fp16_embedding_store`                                                                                                      |
| `superadd/components.py`        | `InferenceBatch` (`data/dataclasses/torch/base.py`), `DynamicBufferMixin` (`models/components/base/dynamic_buffer.py`), `GaussianBlur2d` (`models/components/filters/blur.py`) |
| `superadd/post_processor.py`    | `models/image/super_add/post_processor.py` plus the normalization of `post_processing/post_processor.py`, without the Lightning hooks                                          |
| `superadd/metrics.py`           | The default evaluator: `AUROC` (`metrics/auroc.py`) and `F1Score` (torchmetrics `BinaryF1Score`), image and pixel level                                                        |
| `superadd/visualization/`       | `visualization/image/functional.py` (unchanged) and `item_visualizer.py` (imports changed), with the `ImageVisualizer` defaults                                                |
| `superadd/utils.py`             | Pre-processing of `SuperADD.configure_pre_processor`                                                                                                                           |
| `example.py`                    | The training, calibration, test loop that Lightning and `Engine` run                                                                                                           |

With the same backbone weights and seed (and without `--fp16-features`),
these give exactly the same results as anomalib: memory bank, raw and normalized scores and anomaly maps,
thresholds, labels and masks, metric values and visualization images.

Not included: ONNX/OpenVINO export, the `anomalib` CLI, other metrics and
anomalib's dataset classes.

## Setup

```bash
uv venv && uv pip install -r requirements.txt
```

The DINOv3 weights are downloaded from the Hugging Face Hub by `timm` on first
use.

## Usage

```bash
uv run python example.py --train-dir data/train/good --val-dir data/validation/good --test-dir data/test --mask-dir data/ground_truth --output results
```

The test folder uses the MVTec AD layout: images in `test/good` are normal,
other subfolders are anomalous, and masks are `<mask-dir>/<subfolder>/<stem>_mask.png`.
`--mask-dir` is optional; without it only image-level metrics are computed.
Images inside `--mask-dir` are skipped as test images, so the mask folder may
lie inside the test folder.

`--scale 0.625` resizes by a factor while keeping the aspect ratio of the
training images (rounded to a multiple of 16), instead of `--image-size H W`.

Outputs in `results/`:

- `scores.csv`: normalized score (`0`-`1`, threshold `0.5`), predicted and true label per image
- `images/`: visualizations (image, ground-truth mask, anomaly heatmap, predicted mask contour)
- `metrics.json`: `image_AUROC`, `image_F1Score`, `pixel_AUROC`, `pixel_F1Score`
- `superadd_checkpoint.pt`: memory bank and post-processor statistics

Run `python example.py --help` for the backbone, image size and patch options.

### MVTec AD 2 with Docker

Needs Docker, an NVIDIA driver and the NVIDIA Container Toolkit. Build the
image from this folder:

```bash
docker build -t superadd .
```

```bash
docker run --rm --gpus all superadd python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False`, the host driver is probably older than the CUDA version
of the PyPI `torch` wheel: add the matching PyTorch index to the `pip install`
line of the `Dockerfile`, e.g. `--extra-index-url https://download.pytorch.org/whl/cu128`.

Run one category (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`,
`wallplugs`, `walnuts`). The dataset path is an example; use the folder that
holds `train/`, `validation/` and `test_public/`:

```bash
docker run --rm --gpus all \
  -v ~/datasets/mvtec_ad_2/can:/data:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/results/can:/results \
  superadd python example.py \
    --train-dir /data/train/good --val-dir /data/validation/good \
    --test-dir /data/test_public --mask-dir /data/test_public/ground_truth \
    --output /results --backbone vit_small_patch16_dinov3
```

This first run uses a small backbone and 448x448 inputs to check the setup.
For the paper's setting, drop `--backbone` (default `vit_huge_plus_patch16_dinov3`)
and add `--scale 0.625 --patch-size 640 --patch-overlap 128 --fp16-features`. The Hugging Face cache mount keeps the downloaded weights between
runs; if the download is refused (401/403), add `-e HF_TOKEN=<token>`.
`test_private` and `test_private_mixed` have no masks and are not used.

#### Memory

The CPU RAM needed while building the memory bank is the limit: all training
features are kept until they are subsampled. Roughly
`train images x tokens per image x 4 layers x feature dim x 4 bytes`
(2 bytes with `--fp16-features`), plus one layer's worth while subsampling.
Tokens per image = (H / 16) x (W / 16); feature dim = 384 (small), 768 (base),
1024 (large), 1280 (huge_plus).

Example, MVTec AD 2 `can` (412 training images, 2232x1024 scaled by 0.625 to
1392x640, 3480 tokens) with huge_plus: about 29 GB + 7 GB in float32, about
15 GB + 4 GB with `--fp16-features`.

`--fp16-features` only changes how the features are stored; distances and the
memory bank stay float32. On 20 `can` training images with huge_plus it changed
anomaly maps by at most 3e-4 of their range and image scores by under 1e-4.
The largest feature value measured there was about 13,000 (layer 31), well
inside the float16 range (65,504); larger values raise an error.

Inference needs about 7-8 GB of GPU memory with huge_plus (weights 3.4 GB,
memory bank 2 GB), independent of the number of test images. Running the whole
model in float16 is not supported: squared feature norms reach about 2.5e8 in
the last layer, which overflows float16 in the distance computation.

### In your own code

```python
import torch
from superadd import Evaluator, SuperADDModel, SuperADDPostProcessor, build_transform, visualize_prediction

model = SuperADDModel(backbone="vit_huge_plus_patch16_dinov3").cuda()
post_processor = SuperADDPostProcessor().cuda()
transform = build_transform((448, 448))  # PIL image -> normalized tensor

with torch.no_grad():
    model.train()
    for images in train_batches:                    # normal images, (B, 3, H, W)
        model(images.cuda())                        # collects features
    model.subsample_embedding()                     # builds the memory bank (only once)
    model.eval()

    for images in validation_batches:               # normal images
        post_processor.update(model(images.cuda()))
    post_processor.compute()                        # thresholds + min/max

    result = post_processor(model(test_images.cuda()))
    result.pred_score, result.pred_label            # (B,)      in [0, 1], bool
    result.anomaly_map, result.pred_mask            # (B, H, W) in [0, 1], bool

image = visualize_prediction("test.png", result.anomaly_map[0], result.pred_mask[0])

evaluator = Evaluator()
evaluator.update(result, gt_label, gt_mask)         # gt_mask optional, (B, H, W)
evaluator.compute()                                 # {"image_AUROC": ..., ...}
```

To reload a checkpoint written by `example.py`:

```python
ckpt = torch.load("results/superadd_checkpoint.pt")
model = SuperADDModel(backbone="vit_huge_plus_patch16_dinov3")
model.load_state_dict(ckpt["model"], strict=False)  # memory bank only
model.eval()
post_processor = SuperADDPostProcessor()
post_processor.load_state_dict(ckpt["post_processor"])
```

## Notes (from the anomalib README)

- Each side of the input image must be at least `patch_size`. `patch_size` and
  `patch_overlap` must be multiples of the backbone's patch size (16).
- To match the paper: scale MVTec AD 2 images by 0.625 while keeping the aspect
  ratio, and use `patch_size=640` and `patch_overlap=128`. This uses a lot of
  memory. The authors also use brightness augmentation in `[0.8, 1.2]`.
- The paper's reported results include extra post-processing that is not
  implemented here: morphological closing with several thresholds and filling
  of closed regions, and downscaling the maps by 4 for evaluation.
