# Shrimp Counting & Analysis

## Run on a wired Android phone

With USB debugging authorized and the backend environment installed, run
`run_phone.bat -Install` from the project root for the first install. After a
reconnect, double-click `run_phone.bat`. The launcher reuses the server, restores
ADB forwarding and opens AquaScan. No Cursor terminal or Wi-Fi address is needed.
Use `run_phone.bat -Stop` to shut down the managed server.

On the phone open **Home → Shrimp Counting & Analysis**, take a straight-down photo
or choose one from the gallery, then tap **Analyze Shrimp**. Check the colored
masks against the original. A count of zero means no masks were detected. A
manual review result withholds the count. The app keeps the original resolution
for measurements. Use a reference measured in the original photo for millimeters.

The launcher uses `backend/.venv`, host loopback port 8012, phone port 8000,
ONNX fish classification and local YOLO preloading. When the verified local
TorchVision MobileNetV3 Large V2 cache is present it is used for the fish presence
check, avoiding the failing TensorFlow DLL on this laptop. The disease classifier
remains the existing ONNX model. Logs go to `backend/outputs/usb-8012*.log`.
Check `http://127.0.0.1:8012/health` and `http://127.0.0.1:8012/api/shrimp/status`.
The standalone backend examples below use port 8000.

## Counting policy

The single-class YOLO11 checkpoint counts individual masks. In the default
`adaptive` mode, missing SAM access or an unusable mask triggers a flagged
full-image estimate. If a credible bowl rim is found and most candidate mask
centers fall outside, the count is withheld. An unverified rim cannot support
this check. Review the overlay for reflections, debris, and duplicate or merged
detections. The model was trained for white bowls of juvenile shrimp.

For warm, dim, high-resolution fallback photos the USB launcher enables a pilot
lighting adjustment and excludes mask centroids outside a detected bowl rim.
The majority-outside abstention check runs first. The response records
`gate.raw_candidates`, `gate.excluded_outside`, and `gate.lighting_adjusted`.
Rim detection can miss or truncate the bowl. Disable the pilot with
`AQUASCAN_SHRIMP_NORMALIZE_PHONE=0` before starting a matched research run.

With SAM 3 available, the primary water mask is checked against a second prompt,
horizontal flip and vertical flip. Failed alternate views contribute zero Dice.
The report includes agreement, confidence, coverage, component count, holes,
circularity and bowl overlap when a rim is found. Strong agreement and strict
shape checks permit the hard gate. Plausible masks use the soft gate. These
cutoffs are pilot choices. No real SAM 3 benchmark or calibrated count interval
is available on this installation.

## Models

### 1. Optional SAM 3 water masks

The default is the paper's `facebook/sam3` checkpoint through Hugging Face
Transformers (`Sam3Model` and `Sam3Processor`).

1. Request checkpoint access at <https://huggingface.co/facebook/sam3>.
2. Create a Hugging Face read token.
3. Authenticate on the backend machine:

   ```powershell
   .venv\Scripts\hf.exe auth login
   ```

4. Install `transformers>=5.8.0` and PyTorch using
   `backend/requirements.txt`.

The checkpoint is gated because accepting it shares the account information
listed by Meta. AquaScan cannot accept those terms for you. The SAM component reports `authentication_required` without a token.
Adaptive counting can still run locally.
The official checkpoint is approximately 3.44 GB. On CUDA AquaScan loads it in
FP16 to reduce VRAM use; CPU loading remains FP32 and is substantially slower.

The first analysis downloads/loads the model and can take substantially longer.
To require an already-cached/local checkpoint, set:

```powershell
$env:AQUASCAN_SAM3_LOCAL_FILES_ONLY = "1"
```

SAM 3.1 is newer, but AquaScan does not silently switch to it because the paper
used SAM 3. A compatible alternative model ID can be set explicitly with
`AQUASCAN_SAM3_MODEL` after validation.

### 2. Fine-tuned YOLO11x-seg shrimp checkpoint

Expected default path:

```text
backend/app/ml/shrimp/best.pt
```

Or set an external path:

```powershell
$env:AQUASCAN_SHRIMP_YOLO_WEIGHTS = "D:\models\shrimp-yolo11x-seg-best.pt"
```

If neither path is provided, the service looks for the known local
`backend/train/shrimp/runs/yolo11{x,s}-seg-shrimp-public-v2/weights/best.pt`
runs in that order. A configured missing path fails explicitly. Only use trusted
checkpoints. The checkpoint is validated at load time. It must be an Ultralytics instance
segmentation model with exactly one class named `shrimp`. Generic
`yolo11x-seg.pt`, detection-only weights, and fish classifier weights are not
accepted as deployed shrimp inference weights.

Large model artifacts are Git-ignored.

## Install and run

```powershell
cd backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\hf.exe auth login
.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Check configuration without loading model weights:

```powershell
curl.exe http://127.0.0.1:8000/api/shrimp/status
```

CPU fallback is supported by the libraries but SAM 3 plus YOLO11x-seg can be
slow and memory-intensive. No real-time claim is made. A CUDA-capable GPU is
recommended.

The combined backend loads TensorFlow for fish classification and PyTorch for
shrimp analysis. On constrained GPU hosts, run shrimp inference in a separate
process or pin one framework to CPU to avoid competing VRAM allocations.

## Configuration

| Environment variable | Default | Purpose |
|---|---:|---|
| `AQUASCAN_SAM3_MODEL` | `facebook/sam3` | Transformers model ID or local path |
| `AQUASCAN_SAM3_PROMPT` | `water` | One-concept text prompt |
| `AQUASCAN_SAM3_SCORE_THRESHOLD` | `0.5` | SAM candidate confidence threshold |
| `AQUASCAN_SAM3_MASK_THRESHOLD` | `0.5` | SAM binary mask threshold |
| `AQUASCAN_SAM3_MIN_WATER_AREA_RATIO` | `0.01` | Reject implausibly tiny merged masks |
| `AQUASCAN_SAM3_LOCAL_FILES_ONLY` | `0` | Disable checkpoint downloads |
| `AQUASCAN_SHRIMP_YOLO_WEIGHTS` | `app/ml/shrimp/best.pt` | Fine-tuned checkpoint |
| `AQUASCAN_SHRIMP_CONFIDENCE_THRESHOLD` | `0.5` for custom weights | Local discovered public v2 runs use 0.101 (x) or 0.164 (s) |
| `AQUASCAN_SHRIMP_GATE` | `adaptive` | `full`, `hard`, `soft`, `adaptive`. Hard and soft require SAM |
| `AQUASCAN_SHRIMP_DICE_LOW` / `AQUASCAN_SHRIMP_DICE_HIGH` | 0.70 / 0.92 | Adaptive agreement cutoffs |
| `AQUASCAN_SHRIMP_SOFT_ALPHA` | 0.60 | Outside brightness is multiplied by 1 − alpha |
| `AQUASCAN_SHRIMP_NORMALIZE_PHONE` | Off, on for USB | Pilot adjustment for dim, warm full-frame fallback photos with short side ≥1280 px. Disable for matched gate experiments |
| `AQUASCAN_SHRIMP_PRELOAD` | Off, on for USB | Load the local checkpoint in the background |
| `AQUASCAN_SHRIMP_IOU_THRESHOLD` | `0.7` | YOLO NMS IoU |
| `AQUASCAN_SHRIMP_MASK_THRESHOLD` | `0.5` | YOLO mask binarization |
| `AQUASCAN_SHRIMP_IMAGE_SIZE` | `640` | Stretched square inference size |
| `AQUASCAN_SHRIMP_DEVICE` | `auto` | `auto`, `cpu`, `0`, or CUDA device |
| `AQUASCAN_SHRIMP_TIMEOUT_SECONDS` | `180` | API inference timeout |
| `AQUASCAN_SHRIMP_MAX_CONCURRENT` | `1` | Concurrent GPU analyses |
| `AQUASCAN_SHRIMP_ARTIFACT_TTL_SECONDS` | `3600` | Temporary image lifetime |

The research protocol calls for tuning on separate validation sessions. The
local threshold comparison below used the available image split only.

## API

### Analyze

`POST /api/shrimp/analyze`

Multipart fields:

- `file` (required): JPEG, PNG, WebP, GIF, or BMP, up to 15 MB.
- `calibration_reference_mm` (optional): real fiducial length.
- `calibration_reference_px` (optional): measured fiducial pixel length.

Both calibration values are required together. Millimeter results are omitted
without valid calibration.

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/shrimp/analyze `
  -F "file=@D:\images\bowl.jpg" `
  -F "calibration_reference_mm=10" `
  -F "calibration_reference_px=125"
```

Example response shape:

```json
{
  "success": true,
  "analysis_id": "process-unique-id",
  "total_shrimp": 12,
  "gate": {"mode": "adaptive", "route": "hard", "reason": "Pixels outside the water were removed."},
  "image_width": 3024,
  "image_height": 4032,
  "confidence_threshold": 0.101,
  "average_length_px": 41.5,
  "minimum_length_px": 34.2,
  "maximum_length_px": 49.8,
  "average_confidence": 0.947,
  "processing_time": 2.4,
  "calibration_available": false,
  "scale_mm_per_px": null,
  "sam_water_scores": [0.93],
  "detections": [
    {
      "id": 1,
      "class_name": "shrimp",
      "confidence": 0.962,
      "length_px": 42.5,
      "length_mm": null,
      "bounding_box": {"x1": 100, "y1": 120, "x2": 180, "y2": 160},
      "mask_url": "/api/shrimp/artifacts/process-unique-id/mask_001.png",
      "measurement_note": null
    }
  ],
  "images": {
    "original_url": "/api/shrimp/artifacts/process-unique-id/original.png",
    "water_mask_url": "/api/shrimp/artifacts/process-unique-id/water_mask.png",
    "water_gated_url": "/api/shrimp/artifacts/process-unique-id/water_gated.png",
    "annotated_url": "/api/shrimp/artifacts/process-unique-id/annotated.png"
  },
  "warnings": []
}
```

The image fields are temporary URLs rather than base64 data. Artifacts are
deleted at process shutdown and expire after the configured TTL.

Important error codes include `invalid_image`, `water_isolation_failed`,
`model_unavailable`, `image_too_large`, and `inference_timeout`. Strict gates stop if SAM fails.
Full and fallback routes have null water image URLs. Abstention returns
`total_shrimp: null`, no accepted detections and a candidate overlay for manual
inspection. Preview images are capped at 2048 pixels on the long side. Per-mask
PNGs are cropped. Box and length coordinates use the oriented upload.

## Local pilot and reproducible checks

The local Roboflow v2 export has 622 training, 63 validation and 22 test images.
An exploratory full-image sweep over confidence 0.050 to 0.300 by 0.001
selected 0.101 for YOLO11x and 0.164 for YOLO11s. The sweep initially treated
empty label files as zero. An audit identified 56 empty training labels, eight
validation labels and one test label, including images with visible shrimp.
Review these files before retraining or freezing a publication protocol.

The YOLO11x pilot scored 20 of 21 test images with nonempty polygon labels,
with one abstention. MAE was 40.0 shrimp, RMSE 50.94 and mean signed error
−10.5. One additional test image had an empty label file and was excluded.
These are image-level estimates with a flagged full-image fallback. They
do not demonstrate the proposed SAM gate improvement or cross-session accuracy.
The 640 × 640 test images do not exercise phone lighting adjustment.

Run from `backend` with the USB server running. The JSON records the checkpoint
hash, split, per-image counts, route, missing labels and coverage.

```powershell
.venv\Scripts\python.exe -m train.shrimp.evaluate_counts --split test --output outputs/shrimp-test.json
```

## Roboflow and training

The existing local export and checkpoint need no cloud credentials for inference.
To retrieve a fresh authorized dataset, use an isolated export environment with
the optional `roboflow` SDK and PyYAML, set `ROBOFLOW_API_KEY` in that shell,
and run this from `backend`. The destination must be new. No phone photos or
model weights are uploaded.

```powershell
python -m train.shrimp.download_roboflow --output data/shrimp_official_v2
```

The paper's public CC BY 4.0 Roboflow project is:

<https://universe.roboflow.com/yathish-8yqj0/shrimp-o6rvc-8j1pm-comdo/dataset/2>

Its 707 accessible source records can be prepared with
`train/shrimp/prepare_public_dataset.py`. The utility downloads source images,
validates polygon labels, normalizes every accidental source class ID to the
single deployment class `shrimp`, and records attribution in `manifest.json`.
The current public source split is 622 train / 63 validation / 22 test. This is
not the paper's reported processed split, so results from it must not be
presented as a reproduction of the paper metrics.

Alternatively, sign in to Roboflow and export the project as **YOLOv11
Segmentation** (polygon labels), not object detection. Expected structure:

```text
shrimp-dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

`data.yaml` must resolve train/validation/test paths and contain:

```yaml
nc: 1
names: [shrimp]
```

The paper's processed set contains 1,825 train, 72 validation, and 154 test
images (2,051 total from 707 source images). Its preprocessing was auto-orient
plus stretch to 640×640. Training augmentation produced three copies per
training image using horizontal/vertical flips, 90-degree rotations, ±10-degree
horizontal/vertical shear, and ±25% saturation jitter.

Split by complete capture session **before augmentation**. Near-duplicate
frames from one continuous bowl session must not cross splits.

Train from COCO segmentation initialization:

```powershell
cd backend
.venv\Scripts\python.exe -m train.shrimp.train_yolo11_seg `
  --data D:\datasets\shrimp\data.yaml `
  --base-weights yolo11x-seg.pt `
  --epochs 100 `
  --batch-size 8 `
  --device 0
```

The script validates the single `shrimp` class and copies the best checkpoint
to `backend/app/ml/shrimp/best.pt`. Epochs, batch size, confidence, and IoU
defaults are operational starting points; the paper does not disclose all of
these hyperparameters, so tune and freeze them on validation.

YOLO11x-seg at 640 pixels can train with batch size 1 on the tested 6 GB GTX
1660 Ti, but it spills beyond dedicated VRAM on dense frames and is slow.
Larger batches are not viable on that card. Use a larger GPU for the paper's
architecture, or explicitly document any switch to YOLO11m/s/n-seg as a
hardware-driven deviation. Do not label a smaller model as YOLO11x-seg.

## Coordinate and measurement behavior

The app auto-orients the upload and preserves the original RGB frame. The gated
image is stretched to 640×640 to match the paper's training geometry. YOLO
masks and boxes are mapped back to original image coordinates before
measurement and visualization. Count equals the number of retained instance
masks, not the number of raw boxes.

Masks with fewer than 20 detector pixels still count but receive no length.
For each remaining mask AquaScan extracts external contours, keeps the largest contour,
requires at least five points, fits `cv2.fitEllipse`, and reports the larger
ellipse axis. This is an approximate geometric proxy. Merged masks, curved
bodies, and partial occlusion can make it too long.

## Verification

```powershell
cd backend
.venv\Scripts\python.exe -m pytest tests\test_shrimp_analysis.py -v
.venv\Scripts\python.exe -m pytest tests -v
```

Unit/API tests use deterministic fake SAM and YOLO services; they verify image
decoding, mask OR/gating, ellipse length, calibration, mask-based counting,
artifact serving, strict gates, flagged fallback, and abstention. Testing real
water masks requires SAM 3 access. The local detector works independently.

## Scope and limitations

The reported paper metrics describe its fixed imaging-box protocol and are not
guarantees for AquaScan or arbitrary photos. The method targets 3–4 week shrimp
in a centered white bowl viewed straight down through a fixed lid hole.

- Touching shrimp can merge into one mask.
- Pale shrimp and dense overlaps can be missed.
- Glare can break water isolation.
- Under-segmented water can remove real shrimp.
- Over-segmented water can restore dry-bowl false positives.
- Results do not establish generalization to ponds, textured tanks, older
  shrimp, or unconstrained handheld views.
- The paper reports source-level split results; session-level leakage control
  and confidence intervals remain outstanding research requirements.

## Licensing

Ultralytics is distributed under AGPL-3.0 unless covered by a separate
enterprise license. SAM 3 code and checkpoints have Meta/Hugging Face access
and license terms. Review both before distributing AquaScan commercially or as
a hosted service.
