# PawVision AI

PawVision AI is a production-minded Cat vs Dog image classification application built around the two trained Keras models in this project. It provides a polished React interface, a documented FastAPI service, model comparison, and a safe deployment path for local Docker, Vercel, Render, and Hugging Face Hub.

## Architecture

```text
Browser (React + Vite + Tailwind)
        │ multipart image upload
        ▼
FastAPI /predict or /compare ──► one-time model registry ──► .keras models
        │                               │
        └──────── JSON probabilities ◄──┘
```

## What the notebook established

Both saved files are complete Keras models, not weights-only files. The notebook uses RGB images resized to 150×150 and `ImageDataGenerator(rescale=1./255)`. Its binary class mapping is `0 = Cat`, `1 = Dog`; both models use a single sigmoid output, so the output is the Dog probability and Cat is `1 - output`.

| Model | Architecture | Parameters | Notebook validation metrics |
| --- | --- | ---: | --- |
| Custom CNN | 3 convolutional blocks, batch normalization, pooling, dropout, dense sigmoid head | 10,906,273 | Accuracy 0.9313 · F1 0.9316 · AUC 0.9813 |
| MobileNetV2 | ImageNet MobileNetV2 backbone, global average pooling, dense head, fine-tuned upper layers | 2,591,297 | Accuracy 0.9650 · F1 0.9645 · AUC 0.9957 |

The metrics above are reported by the original notebook; they are not recomputed by the web application. The application does not claim that higher confidence on one image means one model is more accurate.

## Project structure

```text
backend/app/       FastAPI configuration, schemas, preprocessing, loading, inference
backend/tests/     preprocessing reliability tests
frontend/src/      PawVision UI and API client
weights/           original model files (preserved, not copied into Git history)
cnn-cat-vs-dog.ipynb  original training notebook (preserved)
docker-compose.yml
```

## Run locally

Prerequisite: Python 3.11 and Node 20+. The production backend uses TFLite; install `requirements-conversion.txt` only when regenerating artifacts from the original Keras models.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

For conversion or original-Keras fallback work, use `pip install -r requirements-conversion.txt` instead.

In another terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs), and health is at [http://localhost:8000/health](http://localhost:8000/health).

## Docker

Docker Compose builds the frontend and backend and uses the original `weights/` directory at build time. The models are not modified.

```bash
docker compose up --build
```

The frontend is at `http://localhost:5173` and the API is at `http://localhost:8000`.

## API

- `GET /health` — service and model loading status.
- `GET /models` — architecture, input shape, parameter count, and notebook metrics.
- `POST /predict` — multipart fields `file` and `model` (`custom_cnn` or `mobilenet`).
- `POST /compare` — multipart `file`, returning both predictions and whether the classes agree.

Uploads are limited to 10 MB and JPG/JPEG, PNG, and WEBP. Corrupt images, unsupported models, missing uploads, and failed model loads return explicit HTTP errors. Models load once in the FastAPI lifespan. `HF_REPO_ID` can be configured through `PAWVISION_HF_REPO_ID`; missing local files are downloaded from a private or public Hugging Face repository via `huggingface-hub`.

Before either task-specific model runs, the API sends the upload through a separate ImageNet-pretrained MobileNetV2 validator. It uses independent 224×224 MobileNetV2 preprocessing, runs on CPU, maps ImageNet cat labels and dog-breed labels, and requires both a minimum relevant probability and a margin over unrelated top-k labels. Unrelated or uncertain uploads receive HTTP 422 with `Invalid image. Please upload a clear image of a cat or dog.` The frontend displays that message without changing the existing prediction or comparison flow.

Validator thresholds are configurable with `PAWVISION_VALIDATOR_MIN_RELEVANT_PROBABILITY`, `PAWVISION_VALIDATOR_MIN_MARGIN`, and `PAWVISION_VALIDATOR_TOP_K`. They are deliberately not derived from the task-specific sigmoid confidence. For production calibration, collect labeled folders for cats, dogs, humans, cars, flowers, random objects, and unclear images, then tune the thresholds against false-acceptance and false-rejection tradeoffs. The repository includes category and threshold decision tests, but no labeled image fixtures, so it does not claim measured real-image accuracy or perfect detection.

Use the calibration helper after assembling that labeled set:

```bash
cd backend
python tools/calibrate_validator.py path/to/labeled_images
```

It reports the best balanced-accuracy threshold pair for the supplied set but never edits configuration automatically.

## Testing

```bash
cd backend
pytest -q
```

The included tests verify resize/shape/dtype, RGB normalization, WEBP support, and corrupted image rejection. Full model-load and prediction checks require the pinned TensorFlow dependency and the original model files. The current environment did not have TensorFlow installed, so those checks could not be executed here; no prediction result is claimed without an actual loaded model.

## Free-tier deployment notes

Deploy `frontend/` as a Vercel project with `VITE_API_URL` set to the public Render API URL. Deploy `backend/` as a Render Docker web service using the included `render.yaml`. The production artifacts are in the public Hugging Face repository `ArishaArif123/pawvision-ai-models`; set `PAWVISION_MODEL_DIR=/tmp/pawvision-models` and `PAWVISION_INFERENCE_FORMAT=tflite` on Render. `PAWVISION_HF_TOKEN` remains optional for private-repository use.

Production uses float32 TFLite artifacts and `tflite-runtime`; TensorFlow is only needed by the conversion environment. Upload the derived `.tflite` task models and validator to Hugging Face, set `PAWVISION_INFERENCE_FORMAT=tflite`, and use one worker. The full checklist, environment variables, conversion command, and measured memory results are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Known limitations

The supplied notebook has no separate held-out test set; the displayed metrics are validation metrics. No sample image dataset was included, so real-image validator accuracy was not measured. The production artifacts are available in `ArishaArif123/pawvision-ai-models`, and the validator uses exact ImageNet IDs for domestic cats (281–285) and dog breeds (151–268), excluding wild animals and hot dogs. The model is specialized for Cat vs Dog images and may be unreliable on other subjects. The ImageNet validator can false-accept visually similar unrelated images or false-reject unusual, occluded, low-light, or low-quality cat/dog photos; it is a gate, not a perfect detector.
