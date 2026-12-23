# Звіт: Cloud Inference Lab (Етап 4)

## 1. Архітектура та потік даних

Система складається з нативного клієнта **Swift / SwiftUI** (iOS / macOS) та одного контейнеризованого бекенду **FastAPI + YOLOv8n (ONNX Runtime / CPU)** без зайвої інфраструктури (YAGNI: без Kubernetes, БД, S3 чи черг).

```mermaid
flowchart LR
    A["SwiftUI Client (iOS / macOS)"] --> B["ImagePreprocessor (EXIF fix + resize + JPEG/PNG)"]
    B -->|"HTTPS multipart/form-data (binary)"| C["FastAPI Container (/v1/infer/sync)"]
    C --> D["Валідація MIME, формату та ліміту 10 MB"]
    D --> E["ThreadPoolExecutor (decode + letterbox 640×640)"]
    E --> F["ONNX Runtime CPU (yolov8n.onnx)"]
    F --> G["NMS + bbox у пікселях"]
    G -->|"JSON (detections + timings_ms)"| A
    A --> H["Overlay bbox/label + Client RTT"]
```

---

## 2. Методика замірів

* **Скрипт:** [benchmark.py](./benchmark.py) (чистий stdlib + `Pillow`, бінарний `multipart/form-data`, 1 warm-up запит перед прогоном; кожен запит відкриває нове HTTP/HTTPS-з'єднання без keep-alive).
* **Тестове зображення:** [test.jpg](../backend/test.jpg) (`810×1080`, JPEG, `137 419 B`).
* **Параметри:** `--runs 10` послідовних запитів для кожного розміру (`512px`, `1024px`, `original`) та `--burst 10` паралельних запитів для `1024px`.
* **Сирі дані:**
  * Локальний прогін: [benchmark-local.json](./benchmark-local.json) (`http://127.0.0.1:8000`, macOS `arm64`).
  * Хмарний прогін: [benchmark-cloud.json](./benchmark-cloud.json) (`https://cloud-inference-lab-production.up.railway.app`, Railway edge `ams1`, `/healthz` → `HTTP/2 200 OK`).

---

## 3. Порівняльна таблиця: Local vs Cloud (Railway)

| size | Середовище | payload_bytes | upload+rtt (ms) | inference_ms | total_ms | net overhead* (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512px (384×512) | **Local** | 61 046 | 60.6 | 54.4 | 55.8 | 4.8 (8%) | 79.9 |
| 512px (384×512) | **Cloud (Railway)** | 61 046 | 449.6 | 71.4 | 74.9 | 374.7 (83%) | 501.1 |
| 1024px (768×1024) | **Local** | 213 324 | 70.7 | 58.7 | 62.6 | 8.1 (11%) | 80.2 |
| 1024px (768×1024) | **Cloud (Railway)** | 213 324 | 542.5 | 87.3 | 95.9 | 446.6 (82%) | 633.1 |
| original (810×1080) | **Local** | 137 638 | 63.7 | 52.5 | 56.8 | 6.9 (11%) | 70.5 |
| original (810×1080) | **Cloud (Railway)** | 137 638 | 522.3 | 76.0 | 84.1 | 438.2 (84%) | 545.2 |
| burst×10 @ 1024 | **Local** | 213 324 | 255.1 | 119.6 | 238.8 | 16.3 | 375.0 |
| burst×10 @ 1024 | **Cloud (Railway)** | 213 324 | 931.0 | 74.3 | 423.8 | 507.2 | 1270.1 |

*\*`net overhead = upload+rtt − total_ms` (включає DNS, TCP/TLS handshake для нового з'єднання, upload тіла запиту та зворотний RTT).*

### Підсумок Burst (`10` паралельних запитів @ `1024px`)

| Метрика | Local (`127.0.0.1`) | Cloud (Railway `ams1`) | Співвідношення |
| :--- | ---: | ---: | ---: |
| Загальний час (wall time) | 385.9 ms | 1 359.1 ms | **3.52×** довше в хмарі |
| Throughput | **25.91 req/s** | **7.36 req/s** | **3.52×** вище локально |
| `p95` затримка | 375.0 ms | 1 270.1 ms | **3.39×** вище в хмарі |
| Помилки (`4xx/5xx`/timeout) | 0 | 0 | 100% успішних |

* **Warm-up запити:** Local `rtt=62.3 ms` (`total=59.0 ms`), Cloud `rtt=447.7 ms` (`total=87.0 ms`).
* **Примітка про payload:** `1024px` (`213 KB`) більший за `original` (`138 KB`), оскільки вихідний `test.jpg` уже сильно стиснутий, а повторне кодування в JPEG `q=82` підвищило бітрейт. Для реальних фото зі смартфона (12 MP, 3–8 MB) даунскейл до `512px–1024px` зменшує payload у 10–40 разів.

### Команда повторного прогону

```bash
python3 docs/benchmark.py \
  --url https://cloud-inference-lab-production.up.railway.app \
  --image backend/test.jpg \
  --runs 10 --burst 10 \
  --json-out docs/benchmark-cloud.json
```

---

## 4. Висновки про вузькі місця (мережа vs CPU-інференс)

1. **У хмарі головне вузьке місце змінюється з CPU на мережу (повна інверсія).** На локальному loopback мережа займає лише **8–11%** часу (`4.8–8.1 ms`), а **89–92%** — це CPU-інференс. На Railway ситуація зворотна: сам серверний інференс лише в **1.3–1.5×** повільніший (`71.4–87.3 ms` проти `52.5–58.7 ms`), тоді як **82–84%** загального часу (`375–447 ms`) припадає на TCP/TLS handshake, upload і WAN RTT до регіону `ams1`. Зменшення payload з `213 KB` (`1024px`) до `61 KB` (`512px`) уже дало економію **~93 ms** на запит (`542.5 → 449.6 ms`), а HTTP keep-alive у Swift `URLSession` ще додатково прибирає повторний TLS handshake.
2. **Під паралельним навантаженням (`burst×10`) домінує черга воркерів.** У хмарі `total_ms` зростав лінійно від `115 ms` до `761 ms` (середнє `423.8 ms`), при цьому сам `inference_ms` лишався стабільним (`74.3 ms`, діапазон `57–96 ms`). Це ознака чистої послідовної черги (фактично `1` паралельне виконання на контейнер). На локальному macOS із `max_workers=4` 4 інференси йдуть одночасно — через конкуренцію за ядра `inference_ms` зріс (`58.7 → 119.6 ms`), але throughput усе одно у **3.52×** вищий (`25.91` проти `7.36 req/s`).
3. **Стійкість та архітектурний ефект.** Обидва середовища обробили `burst×10` із **`0` помилок** — виконання інференсу в `ThreadPoolExecutor` не блокує event loop FastAPI, а клієнтський ресайз (`512px`/`1024px`) у поєднанні з бінарним `multipart/form-data` дає передбачувані затримки навіть на віддаленому PaaS.
