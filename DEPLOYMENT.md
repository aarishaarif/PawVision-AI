# Free deployment checklist

## 1. Hugging Face model repository

Production artifacts are stored in [ArishaArif123/pawvision-ai-models](https://huggingface.co/ArishaArif123/pawvision-ai-models).

Keep the original files unchanged and upload them for provenance:

```text
best_model.keras
best_mobilenet.keras
```

Run the conversion environment from the repository root:

```bash
pip install -r backend/requirements-conversion.txt
python backend/tools/convert_models.py --validator-weights /path/to/imagenet_mobilenet_v2.h5
python backend/tools/verify_tflite.py --probes 20
```

Upload these derived production artifacts to the same Hugging Face repository:

```text
best_model.tflite
best_mobilenet.tflite
validator_mobilenet_v2.tflite
imagenet_class_index.json
```

The API uses the TFLite files in production. The `.keras` files are retained as
the original model weights and as a local fallback, but TensorFlow is not part
of the production requirements.

## 2. Render

Use the included `render.yaml` or create a Docker web service with `backend/`
as its root. Set:

```text
PAWVISION_HF_REPO_ID=ArishaArif123/pawvision-ai-models
PAWVISION_HF_TOKEN=               # only for a private repository
PAWVISION_ALLOWED_ORIGINS=https://your-vercel-project.vercel.app
PAWVISION_MODEL_DIR=/tmp/pawvision-models
PAWVISION_INFERENCE_FORMAT=tflite
PAWVISION_VALIDATOR_INFERENCE_FORMAT=tflite
PAWVISION_VALIDATOR_LABELS_FILENAME=imagenet_class_index.json
```

The service starts one Uvicorn worker. Hugging Face downloads are cached into
the configured model directory and each interpreter is loaded once during the
FastAPI lifespan. Do not set multiple workers on a 512 MB instance.

## 3. Vercel

Deploy `frontend/` as a Vercel project. Set:

```text
VITE_API_URL=https://your-render-service.onrender.com
VITE_GITHUB_URL=https://github.com/your-account/your-repository
```

The API docs link and all requests use this base URL at build time. If the
frontend domain changes, update Render's `PAWVISION_ALLOWED_ORIGINS` value.

## Memory and verification status

Measured locally on Python 3.13 / TensorFlow 2.20:

| Phase | Peak RSS |
| --- | ---: |
| TensorFlow process before model load | 558.62 MB |
| Both original Keras models loaded | 865.19 MB |
| Original model prediction | 865.19 MB |
| TFLite-only registry, using TensorFlow's fallback interpreter | 678.10 MB |

The last number is not a production-runtime measurement because this machine
does not have `tflite-runtime`; importing TensorFlow for its fallback interpreter
inflates RSS. The production Docker image uses `tflite-runtime` and must be
measured with the Docker command below on a machine with a working Docker
daemon:

```bash
docker build -t pawvision-backend -f backend/Dockerfile backend
docker run --rm --memory=512m \
  -e PAWVISION_HF_REPO_ID=ArishaArif123/pawvision-ai-models \
  -e PAWVISION_MODEL_DIR=/tmp/pawvision-models \
  -e PAWVISION_INFERENCE_FORMAT=tflite \
  -p 8000:8000 pawvision-backend
```

Then record `/health`, one `/predict`, one `/compare`, and one rejected/accepted
validator request. `GET /health` reports process peak RSS. The production
validator TFLite and ImageNet label artifacts are available in
`ArishaArif123/pawvision-ai-models` and are downloaded by filename when absent
locally. The public repository does not require `PAWVISION_HF_TOKEN`; setting it
remains supported for private repositories.

## Conversion decision

Float32 TFLite was accepted for the two task models. Over 20 deterministic random
probes, maximum absolute output differences from the original Keras models were
7.45e-7 for the Custom CNN and 2.19e-6 for MobileNetV2, with zero class changes.
Dynamic-range quantization was tested but rejected: it changed individual
probabilities by as much as 0.0933 without a labeled equivalence set.

ONNX was not adopted because ONNX Runtime/conversion tooling is not installed
and there is no benefit in adding another runtime after TFLite passed the
equivalence gate.
