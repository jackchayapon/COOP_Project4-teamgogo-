# GPU model API services

FastAPI services, one service per model, for PP-DocLayoutV3, two OCR detection
models, Thai OCR recognition, two OCR pipelines, SLANeXt tables, and SigLIP.
Every service exposes `GET /health` and `POST /predict` with an `image` upload.

| Service | Host port | Model / purpose |
| --- | ---: | --- |
| `layout` | 8001 | PP-DocLayoutV3 document layout |
| `text-det-v5` | 8002 | PP-OCRv5_server_det |
| `text-det-v6` | 8003 | PP-OCRv6_medium_det |
| `text-rec-th` | 8004 | th_PP-OCRv5_mobile_rec |
| `ocr-custom` | 8005 | custom detection → perspective crop → recognition |
| `ocr-paddle` | 8006 | requested `PaddleOCR(...).predict()` pipeline |
| `table-wired` | 8007 | SLANeXt_wired |
| `table-wireless` | 8008 | SLANeXt_wireless |
| `siglip` | 8009 | SigLIP zero-shot classification |

## Run

Prerequisites: NVIDIA driver, Docker, and Docker Compose v2. On Linux, install
NVIDIA Container Toolkit. On Windows, use Docker Desktop with WSL2 GPU support.
The shared model image uses CUDA 12.9 / PaddlePaddle 3.3.0 so it supports
Blackwell consumer GPUs (`sm_120`, including RTX 50-series).

```bash
docker compose up --build
```

Compose first builds `model-image` once (it exits immediately), then every
GPU model service reuses `api-service-model:latest`. This avoids downloading the
large PaddlePaddle GPU package separately for every service.

Then open the interactive demo at [http://localhost:8501](http://localhost:8501).
It can upload an image, call one or more services, show the JSON response, and
download each result. The demo can also be started independently after the model
services are already running:

```bash
docker compose up --build demo
```

Run only the standard OCR API:

```bash
docker compose up --build ocr-paddle
curl -X POST http://localhost:8006/predict -F "image=@sample.jpg"
```

For SigLIP, `labels` is required and is a comma-separated list of candidate
classes:

```bash
curl -X POST http://localhost:8009/predict \
  -F "image=@sample.jpg" \
  -F "labels=invoice,receipt,identity card"
```

## Local weights

Mounts are read-only at `/app/weights`. Place a complete Paddle inference export
(`inference.yml`, `inference.pdiparams`, and all other exported files) in the
directory for the corresponding service:

```text
weights/
  det-v5/
  det-v6/
  rec-th/
  layout/
  table-wired/
  table-wireless/
  siglip/
```

When the configured weight directory is empty, the service uses the official
model name and PaddleOCR downloads its model cache on first request. In a
production/offline deployment, provide local weights before starting. Set
`MODEL_DEVICE=cpu` in a `.env` file only for CPU debugging; the Docker image and
Compose configuration are GPU-first by default.

The `ocr-paddle` service preserves the requested settings: `unclip_ratio=2`,
`det_thresh=0.25`, `box_thresh=0.6`, document orientation/unwarping/textline
orientation disabled, MKLDNN disabled, and `device=gpu:0` by default.
