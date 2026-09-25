# Semantic Segmentation for Power Semiconductors

Binary segmentation of ultrasound (SAM) scans of power semiconductor modules. There are two tasks:

| Task | `--task` | Segments |
|------|----------|----------|
| Void defects | `void` | solder voids inside the die attach |
| Chip areas | `chip_area` | the chip regions on the substrate |

Both tasks use the same model: a U-Net with a ResNet50 encoder and scSE decoder attention, built with [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch). It is trained on 256×256 patches. Full images are segmented with sliding-window inference.

![Void defect inference](resource/images/void_inference.png)

## Project structure

```
data/            datasets (not tracked by git)
src/
  dataset.py     image/mask dataset
  model.py       U-Net definition
  engine.py      train / validation / test loops
  utils.py       losses, transforms, optimizer & scheduler factories, logging
config/
  config.py      training hyperparameters (loss, optimizer, scheduler, transforms)
resource/
  images/        example results
train.py         training entry point
infer.py         sliding-window inference on a full image
environment.yaml conda environment
```

## Setup

```bash
conda env create -f environment.yaml
conda activate power-semi-seg
```

The environment installs PyTorch built for CUDA 11.8. Training needs a CUDA GPU. Inference also runs on CPU.

## Data

Put each dataset under `data/` in this layout:

```
data/
  void_defects/            # used by --task void
    train/images/  train/masks/
    valid/images/  valid/masks/
  chip_area/               # used by --task chip_area
    train/images/  train/masks/
    valid/images/  valid/masks/
```

- Images and masks are matched by sorted filename, so each image and its mask must sort to the same position.
- Masks are single-channel images with values **0 = background** and **1 = foreground**, not 0/255.
- Patches are 256×256.

## Training

```bash
python train.py --task void
python train.py --task chip_area --epochs 100 --batch-size 8
```

| Option | Default |
|--------|---------|
| `--data-path` | `data/void_defects` or `data/chip_area` |
| `--work-dir` | `results/<task>_<timestamp>/` |
| `--epochs` | 120 (from `config/config.py`) |
| `--batch-size` | 16 (from `config/config.py`) |

Each run writes to its work dir:

- `log/`: the text training log
- `summary/`: TensorBoard logs
- `checkpoints/`: `latest.pth` and `best-epoch<N>-loss<L>.pth`
- `outputs/`: sample predictions on the validation set

If `checkpoints/latest.pth` already exists in the work dir, training resumes from it. After the last epoch, the best checkpoint is tested on the validation set and the log records mIoU, Dice/F1, accuracy, sensitivity and specificity.

Other settings (loss, optimizer, LR scheduler, transforms) are in `config/config.py`.

## Inference

```bash
python infer.py --task void --image path/to/scan.png --weights results/void_.../checkpoints/best-epoch*.pth
python infer.py --task chip_area --image path/to/scan.png --weights path/to/chip_area.pth --save-patches
```

The script splits the image into overlapping 256×256 patches (stride 64), predicts each patch, and averages the overlaps. Outputs go to `outputs/<task>/` (change with `--output-dir`):

- `mask.png`: the binary mask (0/255)
- `visualizations/sliding_window_visualization.png`: input, binary mask and probability map side by side
- `visualizations/overlay_final.png`: the probability map over the input
- `visualizations/patches/`: per-patch plots, only written with `--save-patches`

The default threshold is 0.5 for `void` and 0.3 for `chip_area`. Change it with `--threshold`.

## Example results

| Void defects: full image | Chip areas: validation patch |
|---|---|
| ![](resource/images/void_inference_overlay.png) | ![](resource/images/chip_area_val_1_overlay.png) |

More examples are in [resource/images/](resource/images/).

## License

MIT. See [LICENSE](LICENSE).
