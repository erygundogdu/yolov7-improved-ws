# Two-stage detection

| Script | Purpose |
| --- | --- |
| `prepare_class_data.py` | Extract 160-pixel crops from class-0 YOLO boxes |
| `generate_dataset.py` | Create train/val/test splits and augment training images |
| `classifier.py` | Train the binary classifier |
| `export_onnx_classifier.py` | Export `yeni.pt` to `classifier.onnx` |
| `detect_two_stage.py` | Run detection, crop classification, and Grad-CAM |
| `create_feature_bank.py` | Select T/NONT detections across an image folder and save a bank |
| `extract_video_frames.py` | Drag a fixed crop and export native-resolution video frames |
| `dino_knn.py` | Optional DINOv2 CLS embeddings, reference selection, and cosine kNN |

## Optional DINOv2 target assignment

Use `--verifier dino` to replace the trained second-stage classifier with reference
embedding kNN or nearest-centroid assignment. The default remains `--verifier classifier`. DINO mode does not
load classifier weights or require Grad-CAM. This implementation uses `dino_ws`
as a reference; it does not import or modify that workspace.

The workflow has three separate commands. Use the same crop for collecting
references and running inference to keep detector object scale consistent.

### 1. Extract a native-resolution video region

```powershell
python detect_two_stage/extract_video_frames.py --source test/nellis_airport.mp4 --output runs/nellis_crop --crop-size 1664 --every 30 --save-video
```

The first frame opens with a fixed 1664x1664 rectangle. Drag **inside the rectangle**
to reposition it, then press Enter to export; Esc cancels. The box stays within
video boundaries. Source dimensions must be at least the crop dimensions.
Every exported image is cropped directly from the source without resizing.
`--every 30` exports every 30th frame as a lossless PNG for reference selection;
use `--every 1` (the default) for every frame. Optional `--save-video` exports
**all frames** as `cropped.mp4` at the original FPS, without audio.

Output contains `frames/`, optional `cropped.mp4`, and `crop.json` with source,
coordinates, size, FPS, and frame counts. Choose an empty output directory.

### 2. Build a feature bank from an image folder

```powershell
python detect_two_stage/create_feature_bank.py --det-weights pt_files/tiny_att_last_best_aircrafts.pt --source runs/nellis_crop/frames --img-size 1664 --classes 2 --reference-bank detect_two_stage/nellis_bank.npz
```

Replace class `2` with your detector class ID. Only the specified classes are
shown; multiple class IDs share one bank. The script processes every supported
image directly in the folder, in filename order (not recursively). Videos in the
folder are ignored. Detection runs on each image and that image opens separately.
Click T detections and press Enter, then click NONT detections and press Enter to
advance. An image can contribute only T, only NONT, both, or neither. Press Enter
twice without selections to skip an image, including images with no detections.
The window title shows the image name and progress.

Click a box again in its own phase to deselect it; B returns to target selection.
Overlapping boxes select the smallest box under the cursor. Esc cancels the entire
session without saving. Unselected boxes are ignored. At least one T and one NONT
are required across the folder. After the last image, the combined bank is saved.
Existing bank files are never overwritten.

### 3. Run inference using the bank

```powershell
python detect_two_stage/detect_two_stage.py --det-weights pt_files/tiny_att_last_best_aircrafts.pt --source runs/nellis_crop/cropped.mp4 --img-size 1664 --classes 2 --verifier dino --reference-bank detect_two_stage/nellis_bank.npz --knn-k 1 --view-img
```

Alternatively, use an image folder as the inference source. Inference reads the
existing bank and never asks for reference selections. The old
`--create-references` option has been removed; use `create_feature_bank.py`.

`--img-size` controls detector resolution and defaults to 1664. YOLO's existing
loader preserves aspect ratio with stride-aware letterboxing within that size;
it does not stretch the source into a square. `--dino-size` independently sets
the crop resolution (default 112, a positive multiple of 14). Both reference
creation and deployment use tight original-image boxes, clipped to the image,
BGR-to-RGB conversion, antialiased bicubic resizing, ImageNet normalization,
the frozen official DINOv2 ViT-B/14 `x_norm_clstoken`, and L2 normalization.
`--alpha` applies only to the original classifier. DINO processes all retained
boxes, including overlapping detections, in batches (`--dino-batch-size`, default 16).

The NPZ stores `T` and `NONT` matrices and model/preprocessing metadata. Deployment
checks the weight SHA-256, crop settings, DINO resolution, and detector class IDs
against the bank and rejects mismatches. It reads the bank without object pickle.
With `--dino-method knn` (the default), each query uses cosine similarity to all references. The closest `--knn-k`
neighbors vote: T becomes YES, NONT becomes NO. Equal vote counts use the closest
reference; exact distance ties favor NONT. k must not exceed the total reference
count. The displayed score is the fraction of neighbors voting for the assigned
label, **not a calibrated probability**; with k=1 it is always 1.00. There is no
unknown/rejection threshold: every retained detection gets a binary assignment.

To compare with class averages, use `--dino-method centroid` in the inference
command. All individual embeddings remain saved in the same bank; no rebuilding
is needed. This method averages normalized T embeddings and NONT embeddings
separately, then L2-normalizes each class mean. The two centroids are computed
once and cached in memory. Each query is assigned to the centroid with higher
cosine similarity; exact ties favor NONT. `--knn-k` is ignored. The displayed
score is the winning centroid's cosine similarity in [-1, 1], not a probability
or a kNN vote fraction. A zero-length class mean is rejected explicitly.

For unit-normalized vectors, squared Euclidean distance equals
`2 - 2 * cosine_similarity`. Consequently, closest Euclidean distance and highest
cosine similarity produce the same assignments, including for the normalized
centroids. Normalizing class means is intentional; comparing unnormalized class
means with Euclidean distance would be a different decision rule.

The defaults reuse the same cached local repository and pretrained weights as
the normal DINOv2 profile in `dino_ws`. To use different locations, set
`--dino-repository C:/path/to/dinov2` and
`--dino-weights C:/path/to/dinov2_vitb14_pretrain.pth`. No automatic download is
performed. Install DINOv2's dependencies (including `timm`) in your environment.
Reference selection needs desktop OpenCV; deployment can run without a window.

Validation: `python -m unittest discover -s tests -p test_dino_knn.py -v`.

## Create a dataset

First collect source images and their YOLO bounding-box annotations:

```text
input_dataset/
  images/
    example.jpg
  labels/
    example.txt
```

Each label file must match its image's filename stem. Each annotation row is
`class_id x_center y_center width height`, with coordinates normalized to 0-1.
The crop script extracts only class-0 boxes. Include examples that can be labelled
as both `target` and `non_target`, with at least three independent source images
per binary class to create all three splits. Annotate source images first if no
YOLO label files exist. This script does not generate bounding-box annotations.

Then run from the repository root:

```powershell
python detect_two_stage/prepare_class_data.py --input "C:\Users\statb\Desktop\yolov7\images_12"
```

Input must contain `images/` and `labels/`, or be an images directory with a sibling
`labels/` directory. Without `--input`, the script prompts for the path. `--labels`
overrides the labels directory. Crops go to `detect_two_stage/crops/` by default.

Sort crops into `target/` and `non_target/` subfolders. YOLO class 0 does not identify
which binary class a crop belongs to. If every crop from an input belongs to one
binary class, use `--class-name target` or `--class-name non_target` to save directly
to that class subfolder.

```powershell
python detect_two_stage/generate_dataset.py --input "detect_two_stage/crops" --augment 2
```

You can also use existing class folders directly:

```powershell
python detect_two_stage/generate_dataset.py --target "C:/data/target" --non-target "C:/data/non_target" --augment 2
```

Output defaults to this script's directory regardless of the working directory:

```text
detect_two_stage/
  crops/
    target/
    non_target/
  dataset/
    train/
      target/
      non_target/
    val/
      target/
      non_target/
    test/
      target/
      non_target/
```

Default split: 80/10/10, seed 42. Override with `--split 0.7 0.15 0.15` or
`--seed 123`. Crops sharing the preparation script's source filename stay in one
split, including across classes. Preserve crop filenames for grouping. Each class
needs at least three independent source images. Small datasets have at least one
source per split, so actual proportions may differ. Arbitrarily renamed duplicates
and related video frames cannot be identified automatically.

`--augment 2` adds two resized/flipped copies per training image. Validation and
test images are copied without augmentation. Source files are retained. Nonempty
output folders are rejected. Use `--output` to select a new crop directory or
`--out` to select a new dataset directory.

## Single-image augmentation

```powershell
python detect_two_stage/generate_dataset.py --image "C:/data/target.jpg" --n 100
```

This preserves the original single-image workflow and defaults to
`detect_two_stage/generated_dataset/target/`. It does not create splits. Use
independent source images for splitting; augmented copies of one image should not
be distributed across training and evaluation sets.

## Training, export, and inference

```powershell
python detect_two_stage/classifier.py
python detect_two_stage/export_onnx_classifier.py
python detect_two_stage/detect_two_stage.py --det-weights "best.pt" --source "images_12/images"
```

Training reads `detect_two_stage/dataset/{train,val,test}`. For custom dataset
output, update `DATASET_DIR` in `classifier.py`. Training initializes from
`resnet18_imagenet.pth` and writes `detect_two_stage/yeni.pt`. Its existing
loop selects checkpoints using training accuracy; validation and test data are
loaded but not evaluated. Export reads `detect_two_stage/yeni.pt` and writes
`detect_two_stage/classifier.onnx`. Inference defaults to the same classifier
checkpoint; `--cls-weights` overrides it. These default artifact paths are anchored
to the scripts' directory, regardless of the working directory.

Inference saves results under `runs/detect_two_stage/exp` by default. Shared YOLO
code remains in `models/` and `utils/`. Inference requires `pytorch_grad_cam` from
the `grad-cam` package.

Run the scripts directly from `detect_two_stage/`; the old root-level wrappers
have been removed. `images_12/generate_dataset.py` still forwards to the generator
here.
