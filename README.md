# Cloud Inference Lab

Лабораторна робота з дисципліни «Хмарні обчислення»: контейнеризований сервіс інференсу **FastAPI + YOLOv8n (ONNX/CPU)** та нативний клієнт **Swift / SwiftUI**.

## Структура проєкту

```text
.
├── backend/
│   ├── app/                # FastAPI-сервіс (config, schemas, inference, main)
│   ├── models/yolov8n.onnx # Ваги моделі YOLOv8n (ONNX, ~12 MB)
│   ├── scripts/            # Скрипт переекспорту моделі (не входить у Docker-образ)
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── railway.toml        # Конфіг деплою для Railway
│   └── requirements.txt
├── docker-compose.yml      # Локальний запуск на macOS / Linux / Windows
├── docs/
│   ├── benchmark.py        # Скрипт замірів (512px / 1024px / original + burst)
│   └── report.md           # Звіт: схема, таблиця замірів і висновки
├── ios-client/             # Swift / SwiftUI клієнт (iOS 17+ / macOS 14+)
└── render.yaml             # Конфіг деплою для Render
```

## API контракт

* `GET /healthz` → `200 OK`: `{"status": "ok", "model_version": "yolov8n-onnx-v1"}`
* `POST /v1/infer/sync` → `multipart/form-data` з полем `file` (JPEG/PNG, макс. 10 MB) → JSON з `model_version`, `image`, `timings_ms` (`decode`, `inference`, `total`), `detections` (`label`, `confidence`, `bbox: [x1, y1, x2, y2]`).
* Інтерактивна документація (зручно для перевірки на Linux/Windows): `http://localhost:8000/docs`

---

## 1. Локальний запуск у Docker (macOS / Linux / Windows)

Потрібен встановлений Docker Desktop (або Docker Engine + Compose на Linux).

```bash
docker compose up --build
```

Або напряму через `docker`:

```bash
docker build -t cloud-inference-backend ./backend
docker run --rm -p 8000:8000 cloud-inference-backend
```

Перевірка:

```bash
curl http://localhost:8000/healthz
curl -F "file=@backend/test.jpg" http://localhost:8000/v1/infer/sync
```

> На PowerShell (Windows) використовуй `curl.exe` замість `curl` (бо `curl` — це аліас `Invoke-WebRequest`):
> ```powershell
> curl.exe -F "file=@backend/test.jpg" http://localhost:8000/v1/infer/sync
> ```

---

## 2. Локальний запуск без Docker (Python)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 3. Деплой у хмару (публічний HTTPS URL)

> **Важливо:** переконайся, що `backend/models/yolov8n.onnx` закомічений у Git-репозиторій (він важить ~12 MB, тому входить без Git LFS).

### Варіант A: Railway (рекомендовано для замірів — до 1 vCPU на free-плані)

1. Запуш репозиторій на GitHub.
2. На [railway.app](https://railway.app) створи проєкт → **Deploy from GitHub repo**.
3. У **Settings → General**:
   * **Root Directory:** `backend`
4. Railway автоматично підхопить `backend/Dockerfile` та `backend/railway.toml`.
5. У **Settings → Variables** за потреби додай `MAX_WORKERS=1` (для економії RAM на 512 MB інстансі).
6. У **Settings → Networking** натисни **Generate Domain**, щоб отримати публічний `https://...up.railway.app`.

### Варіант B: Render (запасний, 0.1 CPU на free-плані)

1. Запуш репозиторій на GitHub.
2. На [render.com](https://render.com) → **New → Blueprint** та обери репозиторій (підхопить `render.yaml`).
3. Після збірки отримаєш `https://...onrender.com`.

### Перевірка Definition of Done (Етап 2)

```bash
curl https://<твій-публічний-домен>/healthz
# Очікується: {"status":"ok","model_version":"yolov8n-onnx-v1"}

curl -F "file=@backend/test.jpg" https://<твій-публічний-домен>/v1/infer/sync
```
