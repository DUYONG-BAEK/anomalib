# SuperADD (standalone)

SuperADD from anomalib (`src/anomalib/models/image/super_add`), extracted so it
runs as plain PyTorch, with no anomalib or Lightning installed.

Paper: [SuperADD](https://arxiv.org/abs/2605.14808). Original code:
[LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD). License: Apache-2.0
(same as anomalib).

## Contents

| File                         | Taken from (anomalib)                                                                                                                                                          |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `superadd/torch_model.py`    | `models/image/super_add/torch_model.py`, unchanged except for its imports and the optional `fp16_embedding_store`                                                              |
| `superadd/components.py`     | `InferenceBatch` (`data/dataclasses/torch/base.py`), `DynamicBufferMixin` (`models/components/base/dynamic_buffer.py`), `GaussianBlur2d` (`models/components/filters/blur.py`) |
| `superadd/post_processor.py` | `models/image/super_add/post_processor.py` plus the normalization of `post_processing/post_processor.py`, without the Lightning hooks                                          |
| `superadd/metrics.py`        | The default evaluator: `AUROC` (`metrics/auroc.py`) and `F1Score` (torchmetrics `BinaryF1Score`), image and pixel level                                                        |
| `superadd/visualization/`    | `visualization/image/functional.py` (unchanged) and `item_visualizer.py` (imports changed), with the `ImageVisualizer` defaults                                                |
| `superadd/utils.py`          | Pre-processing of `SuperADD.configure_pre_processor`, with optional training augmentations applied where anomalib's datamodules apply them                                     |
| `example.py`                 | The training, calibration, test loop that Lightning and `Engine` run                                                                                                           |

With the same backbone weights and seed (and without `--fp16-features`),
these give exactly the same results as anomalib: pre-processed images and
masks (also with brightness augmentation), memory bank, raw and normalized
scores and anomaly maps, thresholds, labels and masks, metric values and
visualization images.

### Scope

The goal is to use anomalib's SuperADD on its own. Included is what anomalib's
SuperADD uses or what its documentation tells users to do; anomalib's general
framework features are left out.

| Item                                                                                                                                  | Status   | Reason                                                                                                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model, post-processing, default metrics, visualization, pre-processing                                                                | included | What SuperADD runs in anomalib                                                                                                                                            |
| Brightness augmentation of training images (`--brightness`)                                                                           | included | anomalib's SuperADD README recommends it to replicate the paper                                                                                                           |
| Seed (`--seed`)                                                                                                                       | included | Subsampling, pixel sampling and augmentation are random; anomalib seeds them via `seed_everything`                                                                        |
| Model settings in the checkpoint, testing from a checkpoint without training (`--checkpoint`)                                         | included | anomalib stores the model's hyperparameters in its checkpoints and predicts from one with `Engine.predict(ckpt_path=...)`                                                 |
| `--scale`, `--fp16-features`, skipping `--mask-dir` in the test list, `Dockerfile`                                                    | added    | Not in anomalib; off by default or only replace what anomalib's dataset classes and README do by hand                                                                     |
| Post-processor switches (`enable_normalization`, `enable_thresholding`, `enable_threshold_matching`)                                  | left out | With normalization off, anomalib compares raw scores with the normalized threshold 0.5; threshold matching never applies to SuperADD. Use the model output for raw scores |
| Whole model in float16 (`precision="float16"`)                                                                                        | left out | Squared feature norms overflow float16 (see Experiments)                                                                                                                  |
| Other metrics (AUPRO, AUPR, PIMO, ...), logging, dataset classes, general augmentation pipeline, ONNX/OpenVINO export, `anomalib` CLI | left out | General anomalib framework, not specific to SuperADD                                                                                                                      |

The model averages the per-layer distances exactly as anomalib does, including
the domination by the last layer described in Experiments.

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

`--brightness 0.2` randomly scales the brightness of each training image by a
factor in `[0.8, 1.2]` (the paper's setting). It is applied to the `[0, 1]`
image before resizing, as anomalib's `train_augmentations`; validation and test
images are not augmented.

`--seed 0` makes runs repeatable: without it, coreset subsampling, the pixel
sampling of the threshold and the augmentation differ from run to run.

`--checkpoint results/superadd_checkpoint.pt` skips training and calibration
and only tests, with the memory bank, thresholds and settings (backbone,
`--patch-size`, `--patch-overlap`, image size) of that run; `--train-dir` and
`--val-dir` are then not needed, and these settings on the command line are
ignored. Use another `--output` folder to keep the earlier results. Checkpoints
written before this option was added have no settings and cannot be used.

```bash
uv run python example.py --checkpoint results/superadd_checkpoint.pt --test-dir data/test --mask-dir data/ground_truth --output results_test
```

Outputs in `results/`:

- `scores.csv`: normalized score (`0`-`1`, threshold `0.5`), predicted and true label per image
- `images/`: visualizations (image, ground-truth mask, anomaly heatmap, predicted mask contour)
- `metrics.json`: `image_AUROC`, `image_F1Score`, `pixel_AUROC`, `pixel_F1Score`
- `superadd_checkpoint.pt`: memory bank, post-processor statistics and settings (`config`: backbone, patch size and overlap, image size)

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
and add `--scale 0.625 --patch-size 640 --patch-overlap 128 --brightness 0.2 --fp16-features`.
The Hugging Face cache mount keeps the downloaded weights between runs; if the
download is refused (401/403), add `-e HF_TOKEN=<token>`.
`test_private` and `test_private_mixed` have no masks and are not used.

#### Memory

The CPU RAM needed while building the memory bank is the limit: all training
features are kept until they are subsampled. Estimate:
`train images x tokens per image x 4 layers x feature dim x 4 bytes`
(2 bytes with `--fp16-features`), plus one layer's worth while subsampling.
Tokens per image = (H / 16) x (W / 16); feature dim = 384 (small), 768 (base),
1024 (large), 1280 (huge_plus).

For MVTec AD 2 `can` at `--scale 0.625` with huge_plus this gives about
29 + 7 GB in float32, too much for a 30 GB machine, so use `--fp16-features`
(about 15 + 4 GB). GPU memory stays around 7-8 GB and does not grow with the
number of test images. Measurements and the reasoning behind `--fp16-features`
are in [Experiments](#experiments-mvtec-ad-2).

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
ckpt = torch.load("results/superadd_checkpoint.pt", map_location="cpu")
config = ckpt["config"]
model = SuperADDModel(config["backbone"], patch_size=config["patch_size"], patch_overlap=config["patch_overlap"])
model.load_state_dict(ckpt["model"], strict=False)  # memory bank only
model.eval()
post_processor = SuperADDPostProcessor()
post_processor.load_state_dict(ckpt["post_processor"])
transform = build_transform(tuple(config["image_size"]))
```

## Experiments (MVTec AD 2)

Runs of `example.py` on one machine. These are not the paper's numbers: the
paper also uses extra post-processing (see Notes).

**Setup:** NVIDIA GeForce RTX 5070 Ti 16 GB (one of two used), 30 GB RAM +
15 GB swap, driver 620.70.06, Docker image from this folder (`python:3.12-slim`,
PyPI packages). Data: training on `train/good`, calibration on
`validation/good`, evaluation on `test_public` (`good` and `bad` with masks).

### Results per category

Paper setting: huge_plus backbone, `--scale 0.625 --patch-size 640
--patch-overlap 128 --brightness 0.2 --seed 0 --fp16-features`.

| Category    | Training images | Image size (W x H) | Input (H x W) | Features in RAM (estimate) | image AUROC | image F1 | pixel AUROC | pixel F1 |
| ----------- | --------------- | ------------------ | ------------- | -------------------------- | ----------- | -------- | ----------- | -------- |
| can         | 412             | 2232 x 1024        | 640 x 1392    | 14.7 GB                    | 0.526       | 0.522    | 0.715       | 0.000    |
| fruit_jelly | 263             | 2100 x 1520        | 944 x 1312    | 13.0 GB                    | 0.898       | 0.750    | 0.916       | 0.419    |
| vial        | 291             | 1400 x 1900        | 1184 x 880    | 12.1 GB                    | 0.989       | 0.966    | 0.978       | 0.479    |

- With the same code and settings, `fruit_jelly` and `vial` reach image AUROC
  0.90 and 0.99: the results near 0.5 below are specific to `can`.
- Features in RAM: the estimate of [Memory](#memory) in float16, before
  subsampling.
- Testing `vial` again from its checkpoint (`--checkpoint`, no training) gave
  the same `metrics.json`.

### Results: `can`

Only the last run uses the paper's brightness augmentation.

| Backbone  | Input (H x W)            | Patch / overlap | `--fp16-features` | Augmentation (seed)      | image AUROC | image F1 | pixel AUROC | pixel F1 |
| --------- | ------------------------ | --------------- | ----------------- | ------------------------ | ----------- | -------- | ----------- | -------- |
| small     | 448 x 448                | 448 / 16        | no                | none                     | 0.539       | 0.570    | 0.657       | 0.000    |
| small     | 640 x 1392 (scale 0.625) | 640 / 128       | no                | none                     | 0.524       | 0.525    | 0.799       | 0.002    |
| huge_plus | 640 x 1392 (scale 0.625) | 640 / 128       | yes               | none                     | 0.487       | 0.600    | 0.740       | 0.000    |
| huge_plus | 640 x 1392 (scale 0.625) | 640 / 128       | yes               | `--brightness 0.2` (`0`) | 0.526       | 0.522    | 0.715       | 0.000    |

small = `vit_small_patch16_dinov3`, huge_plus = `vit_huge_plus_patch16_dinov3`.
Higher resolution raised pixel AUROC; the huge_plus backbone did not improve on
small here, and image AUROC stayed near 0.5 in all runs. Runs without a seed
vary from run to run, so differences of a few hundredths are not meaningful.

### Lighting conditions (`can`)

All training and validation images of `can` are `regular`; `test_public` has
six conditions with 12 good and 15 bad images each. Image AUROC per condition
from `scores.csv` (normalized scores), huge_plus runs above:

| Condition    | no augmentation | `--brightness 0.2` |
| ------------ | --------------- | ------------------ |
| regular      | 0.567           | 0.539              |
| underexposed | 0.561           | 0.606              |
| overexposed  | 0.328           | 0.556              |
| shift_1      | 0.428           | 0.717              |
| shift_2      | 0.500           | 0.500              |
| shift_3      | 0.500           | 0.500              |

- Brightness augmentation helped where the change is in brightness: the mean
  normalized score of good `overexposed` images fell from 0.605 to 0.161
  (`regular`: 0.212 and 0.168).
- All 54 `shift_2` and `shift_3` images, good and bad, get the maximum
  normalized score 1.0 in both runs: they are outside the training
  distribution in a way that brightness augmentation does not cover.
- Even within `regular`, image AUROC is only about 0.55. With 12 and 15
  images per condition, the standard error is about 0.1.

### Per-layer diagnosis (`can`)

Distance maps of each layer from the memory bank of the `--brightness 0.2`
run, with raw (not normalized) scores; pixel AUROC on maps downscaled by 4:

| Layer | Mean, good pixels | Mean, defect pixels | Defect / good | Share of the averaged map |
| ----- | ----------------- | ------------------- | ------------- | ------------------------- |
| 7     | 0.0198            | 0.0327              | 1.654         | 1.3%                      |
| 15    | 0.0796            | 0.1238              | 1.556         | 5.3%                      |
| 23    | 0.2007            | 0.3055              | 1.522         | 13.3%                     |
| 31    | 1.2038            | 1.4550              | 1.209         | 80.0%                     |

| Map                                                     | image AUROC | pixel AUROC | image AUROC, `regular` only |
| ------------------------------------------------------- | ----------- | ----------- | --------------------------- |
| Layer 7 only                                            | 0.534       | 0.835       | 0.556                       |
| Layer 31 only                                           | 0.528       | 0.676       | 0.539                       |
| Mean of all layers (anomalib, this code)                | 0.522       | 0.715       | 0.522                       |
| Mean of layers 7, 15, 23                                | 0.558       | 0.802       | 0.628                       |
| Mean of all layers, each divided by its validation mean | 0.526       | 0.804       | 0.561                       |

- Layer 31 has the largest distances, so it makes up 80% of the averaged map,
  but it separates defects worst. Balancing the layers raises pixel AUROC from
  0.715 to about 0.80.
- No layer combination lifts image AUROC clearly above 0.5, also within
  `regular`: the low image AUROC is not caused by the layer averaging.
- The code keeps anomalib's averaging. Choosing layers on `test_public`
  results would tune the method on its own test set.

### Memory during the huge_plus run (`can`)

Snapshot taken once during training, not the peak:

|                                         | Measured                                                                                 | Estimate                                |
| --------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------- |
| RAM (`free -g`, whole machine)          | 22 GB used of 30 GB (about 3 GB were in use before the run), 7 GB available, swap unused | features 15 GB + 4 GB while subsampling |
| GPU memory (`nvidia-smi`, this process) | 7.2 GB of 16 GB                                                                          | 7-8 GB                                  |

### Why `--fp16-features`

**Problem.** Building the memory bank keeps all training features on the CPU.
For huge_plus on `can` at scale 0.625 that is about 29 GB in float32, plus
about 7 GB while subsampling: more than the 30 GB of RAM.

**Options considered.**

- Fewer training images: fits, but trains on less data.
- Smaller backbone (base, large): fits, but is not the paper's setting.
- Whole model in float16 (like anomalib's `precision="float16"`): halves RAM
  and GPU memory, but the distance computation `x^2 + y^2 - 2xy` is then done
  in float16.
- Store only the training features in float16, compute in float32.

**Measurement 1: feature magnitudes.** Maximum per layer over 8 `can`
training images with huge_plus at 640 x 1392 (float16 maximum: 65,504):

| Layer | max \|x\|       | max \|\|x\|\|^2   |
| ----- | --------------- | ----------------- |
| 7     | 226 - 259       | 67,580 - 82,799   |
| 15    | 386 - 425       | 253,162 - 294,920 |
| 23    | 494 - 543       | 1.25e6 - 1.80e6   |
| 31    | 12,781 - 13,270 | 2.46e8 - 2.57e8   |

Squared norms exceed the float16 range in every layer, so a float16 distance
computation overflows: the whole-model float16 option is ruled out. Single
values stay below 65,504 (at most about 13,000, in layer 31, where a few
channels are much larger than the rest), so storing features in float16 does
not overflow. It rounds them: by up to 4 for values between 8,192 and 16,384,
which only occurs in layer 31.

**Measurement 2: effect of float16 storage.** Memory bank from 20 training
images (all features kept, no random subsampling), once in float32 and once
rounded to float16; test features stay float32, as with `--fp16-features`.
On 5 `test_public/bad` images:

| Image           | score (float32) | score (float16 storage) | max \|map diff\| / map range | mean \|map diff\| / map range |
| --------------- | --------------- | ----------------------- | ---------------------------- | ----------------------------- |
| 000_overexposed | 0.73143         | 0.73147                 | 3.1e-4                       | 4.7e-5                        |
| 000_regular     | 0.72671         | 0.72670                 | 3.2e-4                       | 4.8e-5                        |
| 000_shift_1     | 0.78751         | 0.78755                 | 3.5e-4                       | 4.6e-5                        |
| 000_shift_2     | 1.01938         | 1.01938                 | 2.9e-4                       | 3.3e-5                        |
| 000_shift_3     | 1.02994         | 1.02994                 | 2.8e-4                       | 3.3e-5                        |

**Decision.** Store training features in float16 and cast them back to float32
for subsampling and the memory bank (`--fp16-features`). It halves the feature
RAM and changes scores by at most 4e-5 in the test above. It is off by default,
so without it results stay identical to anomalib. A feature value above the
float16 range raises an error instead of being stored as infinity.

## Notes (from the anomalib README)

- Each side of the input image must be at least `patch_size`. `patch_size` and
  `patch_overlap` must be multiples of the backbone's patch size (16).
- To match the paper: scale MVTec AD 2 images by 0.625 while keeping the aspect
  ratio, and use `patch_size=640` and `patch_overlap=128`. This uses a lot of
  memory. The authors also use brightness augmentation in `[0.8, 1.2]`.
- The paper's reported results include extra post-processing that is not
  implemented here: morphological closing with several thresholds and filling
  of closed regions, and downscaling the maps by 4 for evaluation.
