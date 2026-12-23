# Pet Cutout

I built a small U-Net from scratch in PyTorch to learn how a model can recognize a pet and trace its outline in a photograph. The model assigns each pixel to one of three classes — **pet**, **background**, or **uncertain boundary**. The goal is to turn those predictions into transparent PNG cutouts.

The project covers the full path from loading Oxford-IIIT Pet photographs and masks to training on a CPU, evaluating the network, and exporting transparent PNGs.

![Best, median, and worst test examples with the original photo, annotated mask, prediction, and pet errors](evaluation/examples.png)

The examples are ranked by pet intersection over union (IoU). Green marks the pet, yellow marks the boundary, and black marks the background. In the error column, **red** shows extra pixels included as pet and **blue** shows missed pet pixels.

## Results

The model reached **73.81% pet IoU** and **84.93% pet Dice** on 3,662 held-out photos. These results use the [corrected test annotations](#2-prepare-the-dataset) and the checkpoint with the lowest validation loss, saved at epoch 19 of 21.

| Class | Precision | Recall | IoU | Dice |
|---|---:|---:|---:|---:|
| Pet | 83.12% | 86.82% | 73.81% | 84.93% |
| Background | 89.88% | 94.09% | 85.08% | 91.94% |
| Boundary | 71.41% | 47.99% | 40.26% | 57.41% |

Across the three classes, macro IoU was **66.38%** and macro Dice was **78.09%**. Overall pixel accuracy was **86.23%**. The per-class scores use pixel counts pooled across the test set. Giving each photograph equal weight yields a mean pet IoU of **72.82%**.

The model recovered 86.82% of the pet interior but only 47.99% of annotated boundary pixels. In the lowest-scoring example, `wheaten_terrier_48`, the dog occupies a small part of the frame near the door. The predicted pet region misses it entirely.

| Training and validation loss | Test confusion matrix |
|:---:|:---:|
| ![Loss curves from the logged epochs](evaluation/loss_curves.png) | ![Confusion matrix with actual classes in rows and predicted classes in columns](evaluation/confusion.png) |

[Summary](evaluation/summary.csv) · [Per-class metrics](evaluation/per_class.csv) · [Pixel counts](evaluation/confusion.csv) · [Training log](models/training_log.csv)

### Comparison with other U-Net implementations

All three models segment Oxford-IIIT Pet photos into pet, background, and boundary. Mean IoU is the average IoU across these three classes.

| Model | Parameters | Evaluation split | Pet IoU | Mean IoU |
|---|---:|---|---:|---:|
| **Pet Cutout (this project)** | **487,331** | Corrected test set (3,662 photos) | **73.81%** | **66.38%** |
| [Avaylon et al. (2022), U-Net without CRF](https://www.oajaiml.com/uploads/archivepdf/80481119.pdf#page=11) | — | Validation | 73.83% | 66.67% |
| [aitazazahsan01/unet-from-scratch](https://github.com/aitazazahsan01/unet-from-scratch) | 17.3M | Test set (3,669 photos) | 82.33% | 75.26% |

Pet Cutout trained entirely on a CPU and scored within 0.02 percentage points of the published baseline on pet IoU. The larger U-Net reported higher scores with about 35 times as many parameters. Differences in evaluation splits, annotation corrections, and training procedures limit direct comparisons.

## Architecture

The [U-Net](unet.py) has **487,331 trainable parameters**. Each [encoder block](unet_blocks.py) applies two padded 3×3 convolutions with ReLU, saves the features for a skip connection, then halves the resolution with max pooling. Each decoder upsamples by nearest neighbor, concatenates the matching skip features, and applies another pair of convolutions.

```text
RGB photo (128 × 128)
       ↓
Encoder 1   16 channels ───── skip ──────→ Decoder 1   16 channels   128 × 128
       ↓                                        ↑
Encoder 2   32 channels ───── skip ──────→ Decoder 2   32 channels    64 × 64
       ↓                                        ↑
Encoder 3   64 channels ───── skip ──────→ Decoder 3   64 channels    32 × 32
       ↓                                        ↑
       └──────── Bottleneck · 128 channels ─────┘                    16 × 16
```

A final 1×1 convolution maps the 16 full-resolution features to three class scores per pixel. Training uses unweighted cross-entropy. At inference, the highest score determines each pixel’s class.

## Installation and usage

### 1. Set up Python

Run these commands in PowerShell from the repository root. This setup uses [PyTorch for CPU](https://pytorch.org/get-started/locally/).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pillow matplotlib
```

### 2. Prepare the dataset

Download both archives from the [Oxford-IIIT Pet dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) and extract them under `data/`. The [dataset loader](pet_dataset.py) expects the following layout.

```text
data/
├── images/                 JPEG photographs
└── annotations/
    ├── trimaps/            PNG masks with matching filenames
    ├── trainval.txt
    └── test.txt
```

The loader resizes photos and masks to 128 × 128 using bilinear and nearest-neighbor interpolation respectively. It scales RGB intensities to [0, 1] and converts raw labels 1, 2, and 3 to class indices 0, 1, and 2.

#### Correct the annotations

I found 14 masks containing only background and one mask with the pet and background labels reversed. The loader reads the split files directly, so these corrections are manual.

**Blank masks.** Remove the entire row for each affected ID from the corresponding split file. You can then delete the matching PNGs in `trimaps/` and keep the photos.

| Split | IDs with blank masks | Photos after removal |
|---|---|---:|
| `trainval.txt` | `saint_bernard_108`, `Egyptian_Mau_162`, `Egyptian_Mau_165`, `Egyptian_Mau_196`, `leonberger_18`, `miniature_pinscher_14`, `saint_bernard_15` | 3,673 |
| `test.txt` | `Egyptian_Mau_20`, `japanese_chin_199`, `keeshond_7`, `Persian_259`, `saint_bernard_60`, `saint_bernard_78`, `wheaten_terrier_195` | 3,662 |

**Inverted mask.** Check `trimaps/Persian_273.png` against the photo. If the grass has raw label 1 and the cat has label 2, swap those two values in a single pass. Keep boundary pixels at 3 and retain the ID in `test.txt`.

**To match the reported experiment**, leave all 3,680 entries in `trainval.txt` and apply only the test corrections. I discovered the annotation issues after training. Removing the seven training entries is an option for a new experiment and changes the seeded training and validation split.

### 3. Train

The repository includes the original training log. The checkpoint files are excluded from Git. On a **fresh clone only**, rename the log before starting so the trainer can create a new one.

```powershell
Rename-Item models/training_log.csv training_log.original.csv
python train.py
```

The [training script](train.py) uses an 80/20 split with seed 42, batches of four, and Adam with a learning rate of 0.001. It saves the best validation weights to `models/best_unet.pth` and the latest training state to `models/last_checkpoint.pth`. To resume an interrupted run, leave the log and checkpoints in place and rerun `python train.py`.

### 4. Evaluate

With `models/best_unet.pth` in place, run the [evaluator](evaluate.py) from the repository root.

```powershell
python evaluate.py
```

This replaces the reports in `evaluation/` using every entry in the local `test.txt`. The evaluator also writes `pet_iou.csv`, ranked from lowest to highest pet IoU, and plots up to four tied worst cases in `examples.png`.

### 5. Export a transparent PNG

[The exporter](inference.py) takes a photo via `--input` and uses `models/best_unet.pth` by default. Use `--weights` for another trained state dictionary. The optional `--output` sets the PNG path. By default, the exporter writes `<photo>_cutout.png` beside the input and refuses to overwrite existing files.

| `--mode` | Treatment of the predicted boundary |
|---|---|
| `soft` (default) | Estimate opacity as pet probability plus half the boundary probability at boundary pixels. Resize the alpha mask with bilinear interpolation. |
| `hard` | Remove the boundary and keep only the predicted pet interior. |
| `inclusive` | Keep the boundary and pet interior fully opaque. |
| `all` | Save all three versions with separate filename suffixes from one prediction. |

The exporter honors photo orientation and applies the resized mask to the original-resolution RGB pixels. The model predicts at 128 × 128, so thin fur and whiskers may be lost. Soft opacity is an approximation based on class probabilities.

#### Test inference on a sample photo

With the virtual environment active and `models/best_unet.pth` in place, run this from the repository root. It uses the first cat in the results figure above. Inference only needs the photo and trained weights, so you can also substitute your own photo without a mask.

```powershell
python inference.py --input data/images/British_Shorthair_271.jpg --output cutouts/cat.png --mode all
```

The exporter creates the `cutouts/` folder and prints three saved paths. Open the PNGs in a viewer that shows transparency as a checkerboard. Check that each image retains the original dimensions, the cat is visible, and the background is transparent. Compare the ears and paws across the three versions.

| File | What to look for |
|---|---|
| `cat_hard.png` | The tightest outline, which may clip some fur. |
| `cat_inclusive.png` | A wider outline that may include some background. |
| `cat_soft.png` | Partially transparent edges where the model predicts a boundary. |

To repeat the test, choose a new output name. If any of the three files already exists, the exporter stops before writing any of them.

## Future improvements

- **Try weighted cross-entropy.** Give boundary pixels more weight during training. Compare boundary recall and IoU against the current baseline, and check whether pet precision drops.
- **Increase image resolution.** Compare 128 × 128 with 256 × 256 inputs to see whether more detail helps the model retain whiskers, paws, and small animals. Measure the extra training time and memory use.
- **Clarify what counts as a boundary.** Review inconsistent annotations around fur, collars, and overlapping objects. Define when to mark a pixel as uncertain and how wide the boundary band should be, then apply those rules consistently across the dataset.

## References

- Ronneberger, Fischer, and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
- Parkhi, Vedaldi, Zisserman, and Jawahar (2012). [Cats and Dogs and the Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
