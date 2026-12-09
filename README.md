# AquaScan — AI-Powered Aquaculture Analysis

A Flutter + FastAPI application with two independent computer-vision
capabilities: freshwater fish disease classification and water-gated shrimp
instance segmentation/counting. Fish diagnosis implements the CNN from
[Tamut et al., *Aquaculture Journal* 2025, 5(1), 6](https://doi.org/10.3390/aquacj5010006).

Shrimp Counting & Analysis uses local YOLO11 segmentation and measures the major
axis of each usable mask in the original image. Adaptive mode can use SAM 3 or
flag full-image estimates for review. See [setup and research limits](backend/SHRIMP_ANALYSIS.md).

**Windows and a USB-connected Android phone** — With the backend environment
and trained weights installed, run `run_phone.bat -Install` once from this folder.
Run `run_phone.bat` after reconnecting the cable. It starts or reuses a local
server at `http://127.0.0.1:8012` and forwards the phone's port 8000.
Use `run_phone.bat -Stop` to stop this server.

---

## At a glance

| Layer | Tech |
|-------|------|
| Frontend | Flutter (Material 3, Dart 3.3+) |
| Backend | FastAPI + Uvicorn (Python 3.11+) |
| Model (primary) | Keras `.h5` (TensorFlow 2.x) |
| Model (fallback) | ONNX Runtime |
| Architecture | Paper-exact CNN — 3 Conv2D blocks → Dense(256) → Softmax (~2.2M params) |
| Input | 150×150 RGB, pixel values divided by 255 |
| Loss / optimizer | `categorical_crossentropy` / Adam |
| Callbacks | `EarlyStopping`, `ReduceLROnPlateau` |
| Dataset | [Kaggle — Freshwater Fish Disease, South Asia](https://www.kaggle.com/datasets/subirbiswas19/freshwater-fish-disease-aquaculture-in-south-asia) — 2,444 images, 7 classes |

---

## Disease classes (matches the paper)

| # | Class | Type |
|---|-------|------|
| 1 | Bacterial Red Disease | Bacterial |
| 2 | Bacterial Aeromoniasis | Bacterial |
| 3 | Bacterial Gill Disease | Bacterial |
| 4 | Fungal Saprolegniasis | Fungal |
| 5 | Healthy Fish | Healthy |
| 6 | Parasitic Disease | Parasitic |
| 7 | Viral – White Tail Disease | Viral |

The Flutter UI also surfaces a synthetic *"No Fish Detected"* class when the
prediction is too uncertain (low max-confidence or high entropy).

---

## Features

- Camera & gallery upload (Android / iOS) and gallery upload on desktop / web
- Dedicated Shrimp Counting & Analysis flow with:
  - SAM 3 `water` mask inspection
  - adaptive hard, soft or flagged full-image YOLO11 segmentation
  - mask-based counts and per-instance confidence
  - original-coordinate pixel length estimates
  - original, water-mask, gated, annotated, and individual-mask views
  - optional manual fiducial calibration for millimeters
- Image preview before prediction
- Result card with:
  - detected disease name
  - confidence percentage
  - **High / Medium / Low confidence tier**
  - cause, symptoms, treatment, prevention
  - recommended next step (tier-aware)
  - low-quality / unrecognisable image warning
  - top-3 predictions with progress bars
- Loading state with animated header
- Connection / "Offline mode" indicator that polls `/health`
- **Google Sign-In (Firebase Auth)** with persistent sessions and a guest-mode
  fallback — see [Authentication setup](#authentication-setup)
- **Dark / light mode** (system default, user-overridable from the account sheet)
- Pre-upload image quality validation (resolution, aspect ratio, file size)
- Scan history with re-open + clear-all
- Disease library — read about each class without scanning
- Persistent, collapsible **Aquaculture AI Assistant**:
  - local Qwen3, Mistral 7B, or Llama 3.1 GGUF inference
  - FAISS retrieval over aquaculture documents
  - automatic CNN prediction context
  - Markdown, token streaming, citations, history, copy, regenerate, and clear
  - no OpenAI or hosted generation API
- Accessibility:
  - `Semantics` labels on result tier badges and status pills
  - Tooltips on connection-status icons
  - Material 3 contrast / responsive layouts
- Offline-friendly:
  - Local Keras `.h5` model (~8.4 MB)
  - ONNX fallback (~8.8 MB) bundled with the repo
  - No network calls for predictions
  - Cleartext HTTP allowed only on local network

---

## Project structure

```
Aquaculture/
├── model/
│   ├── labels.json                  # Class index → disease (canonical source)
│   └── model.h5                     # ← place / generated Keras model here
├── assets/
│   └── diseases.json                # Per-disease metadata (cause/symptoms/treatment/prevention)
├── lib/                             # Flutter app
│   ├── main.dart
│   ├── models/
│   │   ├── disease_model.dart
│   │   └── prediction_result_model.dart
│   ├── screens/
│   │   ├── app_shell.dart
│   │   ├── home_screen.dart
│   │   ├── result_screen.dart
│   │   ├── disease_library_screen.dart
│   │   └── scan_history_screen.dart
│   ├── services/
│   │   ├── api_prediction_service.dart
│   │   ├── backend_status_service.dart
│   │   └── scan_history_service.dart
│   ├── theme/
│   │   └── app_theme.dart
│   └── widgets/
│       ├── backend_status_banner.dart
│       ├── bubble_background.dart
│       ├── confidence_ring.dart
│       └── wave_clipper.dart
├── backend/
│   ├── app/
│   │   ├── core/                    # Shared inference primitives
│   │   │   ├── preprocessing.py     # Paper preprocessing (150×150, /255)
│   │   │   ├── labels.py            # Label loader
│   │   │   └── model_loader.py      # KerasH5Model + OnnxModel (unified)
│   │   ├── ml/
│   │   │   └── fish_disease_classifier.onnx   # Offline ONNX fallback
│   │   ├── services/
│   │   │   └── prediction_service.py
│   │   ├── main.py                  # FastAPI app
│   │   └── models.py                # Pydantic response models
│   ├── train/
│   │   ├── train.py                 # Paper-exact Keras trainer → model/model.h5
│   │   └── evaluate.py              # Confusion matrix + per-class P/R/F1
│   ├── tests/
│   │   ├── smoke_test.py            # End-to-end HTTP test
│   │   └── predict_cli.py           # No-API CLI prediction
│   ├── outputs/                     # Training & evaluation reports (generated)
│   ├── requirements.txt
│   ├── run_backend.bat
│   └── README.md
├── AI chatbot/                      # Local aquaculture RAG assistant
│   ├── aquaculture_assistant/       # RAG, ingestion, prompts, history, API
│   ├── knowledge/                   # Fish-health and water-quality sources
│   ├── models/                      # Local GGUF files (Git-ignored)
│   ├── requirements-assistant.txt
│   └── README.md
├── Freshwater_Fish_Disease_Aquaculture_in_south_asia/   # Kaggle dataset (Train/, Test/)
├── pubspec.yaml
└── README.md
```

---

## Quick start

### 1. Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r "..\AI chatbot\requirements-assistant.txt"
run_backend.bat                                    # or: python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify in a browser:

- http://127.0.0.1:8000/        → service info
- http://127.0.0.1:8000/health  → `model_ready: true` once the model is loaded
- http://127.0.0.1:8000/assistant/health → local LLM and vector-index status
- http://127.0.0.1:8000/docs    → Swagger UI

The embedding model downloads once during assistant setup and is then cached
locally. See [`AI chatbot/README.md`](AI%20chatbot/README.md) for GGUF model
paths, supported knowledge formats, environment variables, and architecture.

### 2. Train `model.h5` (optional but recommended)

If `model/model.h5` does not exist yet, run:

```powershell
cd backend
.venv\Scripts\python.exe -m train.train
```

This saves a new model to `model/model.h5` and writes training stats to
`backend/outputs/`. The backend will pick the new file up automatically on its
next restart. Until then it transparently uses the bundled ONNX fallback.

### 3. Evaluate the model

```powershell
cd backend
.venv\Scripts\python.exe -m train.evaluate
```

Generates `backend/outputs/evaluation_summary.json`, `confusion_matrix.csv`,
and a per-class classification report.

### 4. Flutter app

```bash
flutter pub get
flutter run                # or: flutter run -d windows / chrome / macos
```

The default app URL is `http://127.0.0.1:8000`. To use a LAN server, pass
`--dart-define=AQUASCAN_BACKEND_URL=http://<PC-IP>:8000` to Flutter. An Android
emulator can use `http://10.0.2.2:8000` with the same flag.

For a USB-connected Android device, the backend URL can be supplied without
editing source:

```powershell
adb reverse tcp:8000 tcp:8000
flutter run -d <device-id> --dart-define=AQUASCAN_BACKEND_URL=http://127.0.0.1:8000
```

---

## Authentication setup

Google Sign-In (Firebase Authentication) is fully wired in the app.
Out of the box — before you attach a Firebase project — the login screen
offers **Continue as Guest**, and every feature works without an account.

To enable the Google button:

1. Create a project at [console.firebase.google.com](https://console.firebase.google.com)
   and enable **Authentication → Sign-in method → Google**.
2. Register the Android app (`com.example.aquaculture`) and add your debug
   SHA-1 fingerprint (`cd android && ./gradlew signingReport`).
3. From the project root run:

   ```bash
   dart pub global activate flutterfire_cli
   flutterfire configure
   ```

   This replaces the placeholder `lib/firebase_options.dart` with real
   per-platform options and downloads `android/app/google-services.json`.

Sessions persist automatically (Firebase secure storage); guest mode persists
via `shared_preferences`. Sign out from the avatar → account sheet on the
Home screen.

---

## How `model.h5` is loaded

`backend/app/main.py` resolves the model in this order:

1. `model/model.h5`                    — project-level, primary
2. `backend/app/ml/model.h5`           — secondary (e.g. when packaging)
3. `backend/app/ml/fish_disease_classifier.onnx` — ONNX fallback

The first artifact that loads successfully becomes the active backend.

You can override the default with an environment variable:

```powershell
# Default: prefer Keras .h5 with ONNX fallback
$env:AQUASCAN_MODEL_PREFERENCE = "h5"   # equivalent to no override

# Force the ONNX backend (skip .h5 entirely)
$env:AQUASCAN_MODEL_PREFERENCE = "onnx"
```

Whatever backend is selected, the same preprocessing pipeline runs in front of
it (see `backend/app/core/preprocessing.py`), so inference is identical:

1. EXIF-aware orientation fix.
2. Convert to RGB.
3. Resize to 150 × 150 using LANCZOS.
4. Normalize to `[0, 1]` (divide by 255).
5. Add batch dimension → `(1, 150, 150, 3)`.

If the model cannot be loaded, `/health` reports `model_ready: false` and the
Flutter UI shows a yellow "Model not loaded" pill instead of letting users try
to scan.

---

## Offline usage

Everything required to run AquaScan is shipped or generated locally:

| Asset | Path |
|-------|------|
| Keras model | `model/model.h5` |
| ONNX fallback | `backend/app/ml/fish_disease_classifier.onnx` |
| Label mapping | `model/labels.json` |
| Disease descriptions | `assets/diseases.json` |
| Assistant knowledge | `AI chatbot/knowledge/` |
| Local GGUF models | `AI chatbot/models/` |
| Generated FAISS index | `AI chatbot/vector_db/` |
| Chat history | `AI chatbot/chat_history/assistant_history.sqlite3` |
| Backend code | `backend/...` |
| Flutter app | `lib/...` |

After the first `pip install` and `flutter pub get`, the app does **not** need
internet access. The only outbound HTTP request is to `127.0.0.1:8000` (the
local FastAPI server).

The Flutter UI itself includes:

- A persistent **Offline mode / AI online / Model not loaded** banner.
- A compact connectivity pill in the wave header.
- Scan buttons that refuse to start if the backend is unreachable.

---

## Online usage

The app does not require online services to operate. If a network is present:

- USB mode uses the ADB reverse tunnel. LAN mode uses the explicit build URL.
- Only use a trusted network for unencrypted HTTP. Keep the server on loopback
  when using a USB cable. Optional model downloads require network access.

---

## API reference

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Service info, links to docs |
| `GET` | `/health` | Returns `model_ready`, backend type, device |
| `GET` | `/model/info` | Full `ModelStatus` (paths, num_classes, image_size) |
| `GET` | `/diseases` | List of disease metadata records |
| `POST` | `/predict` | Multipart upload `file` → `PredictionResponse` |
| `GET` | `/api/shrimp/status` | Shrimp model configuration and readiness |
| `POST` | `/api/shrimp/analyze` | Local YOLO11 shrimp analysis with optional SAM 3 |
| `GET` | `/assistant/health` | Local assistant/index status |
| `GET` | `/assistant/models` | Available local GGUF models |
| `GET` / `DELETE` | `/assistant/history/{session_id}` | Persistent chat history |
| `DELETE` | `/assistant/session/{session_id}` | Delete a local assistant session |
| `POST` | `/assistant/prediction-context` | Attach an existing prediction |
| `POST` | `/assistant/chat` | Complete local RAG response |
| `POST` | `/assistant/chat/stream` | NDJSON token stream |
| `POST` | `/assistant/reindex` | Rebuild aquaculture vectors |

**`PredictionResponse`** payload:

```json
{
  "prediction": { "id": 1, "name": "Bacterial Red Disease", "type": "Bacterial", "cause": "...", "symptoms": "...", "treatment": "...", "prevention": "..." },
  "confidence": 0.9521,
  "confidence_tier": "high",
  "source": "keras-h5",
  "filename": "fish.jpg",
  "inference_ms": 18.4,
  "top_predictions": [
    {"disease_id": 1, "disease_name": "Bacterial Red Disease", "confidence": 0.9521},
    {"disease_id": 6, "disease_name": "Parasitic Disease",     "confidence": 0.0287},
    {"disease_id": 2, "disease_name": "Bacterial Aeromoniasis", "confidence": 0.0103}
  ],
  "warning": null,
  "recommendation": "Recommended action: Isolate infected fish, improve aeration, ..."
}
```

---

## Testing prediction without the Flutter app

End-to-end HTTP smoke test (backend must be running):

```powershell
cd backend
.venv\Scripts\python.exe -m tests.smoke_test
```

Direct (no HTTP) CLI prediction:

```powershell
.venv\Scripts\python.exe -m tests.predict_cli --image-path "..\Freshwater_Fish_Disease_Aquaculture_in_south_asia\Test\Bacterial Red disease\Bacterial Red disease (1).jpg"
```

Automated API test suite (validation, determinism, preprocessing parity):

```powershell
cd backend
.venv\Scripts\python.exe -m pytest tests\test_api.py -v
```

Flutter unit + widget tests (auth flows, app boot, guest session restore):

```powershell
flutter test
```

---

## Train / fine-tune the model

The trainer follows the paper as faithfully as the Kaggle dataset allows:

| Setting | Value |
|---------|-------|
| Input | 150×150×3 RGB, /255 |
| Architecture | `Conv2D(128, 5×5) → MaxPool → BN → Dropout(0.25)` × Conv2D(64, 3×3) → MaxPool → BN → Dropout(0.25) → Conv2D(32, 3×3) → MaxPool → BN → Dropout(0.25) → Flatten → Dense(256, relu) → Dropout(0.5) → Dense(K, softmax) |
| Optimizer | `Adam` (LR 1e-3 by default) |
| Loss | `categorical_crossentropy` |
| Callbacks | `EarlyStopping(patience=12)`, `ReduceLROnPlateau(factor=0.5)` |
| Class weights | Inverse-frequency (for imbalanced classes) |
| Augmentation | Rotation, shifts, horizontal flip, zoom, brightness |

Run with custom hyperparameters:

```powershell
cd backend
.venv\Scripts\python.exe -m train.train --epochs 60 --batch-size 32 --learning-rate 0.001
```

Outputs (in `backend/outputs/`):

- `training_history.json` — per-epoch metrics
- `training_summary.json` — config + best val accuracy
- `model/model.h5` — the trained Keras model (in the project root)

---

## Evaluating accuracy / precision / recall / F1

```powershell
cd backend
.venv\Scripts\python.exe -m train.evaluate
```

Writes to `backend/outputs/`:

- `evaluation_summary.json` — accuracy, loss, top-3 accuracy, macro / weighted averages
- `classification_report.json` — per-class precision / recall / F1 / support
- `confusion_matrix.csv` — 7×7 confusion matrix
- `confusion_matrix.json` — same data as JSON

These map directly to the metrics reported in the research paper (accuracy,
precision, recall, F1, confusion matrix, test loss).

---

## Troubleshooting

**`/health` shows `model_ready: false`.**
No `.h5` or `.onnx` model could be loaded. Either drop a trained `model.h5`
into `model/` or run `python -m train.train` to create one.

**Flutter app shows "Offline mode".**
Reconnect USB, allow debugging, and run `run_phone.bat`. For a LAN build, verify
that the server is reachable at the configured `AQUASCAN_BACKEND_URL`.

**400 Bad Request on `/predict`.**
The image is empty, larger than 15 MB, or is in an unsupported format. JPEG,
PNG, WebP, GIF, and BMP are accepted.

**TensorFlow installation fails.**
TensorFlow 2.x officially supports Python 3.9-3.13. The bundled `.venv` was
created with Python 3.13 and TensorFlow 2.21 — if you hit issues, recreate the
venv with `py -3.13 -m venv .venv`.

**PyTorch / ONNX prerequisites missing.**
The legacy ONNX fallback only requires `onnxruntime`; PyTorch is no longer
needed for inference.

---

## Citation

```
Tamut, J., Mangang, Y.A., & Chingakham, C. (2025).
"Image Classification of Freshwater Fish Diseases in South Asian Aquaculture
Using Convolutional Neural Network."
Aquaculture Journal, 5(1), 6. https://doi.org/10.3390/aquacj5010006
```

---

## License

Developed for academic research at Atlantic Technological University (ATU).
