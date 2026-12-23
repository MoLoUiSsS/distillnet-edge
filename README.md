# DistillNet-Edge — Knowledge Distillation for TinyML Sensor Nodes

[![CI](https://github.com/MoLoUiSsS/distillnet-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/MoLoUiSsS/distillnet-edge/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![TinyML C99](https://img.shields.io/badge/TinyML-452%20B%20INT8-orange.svg)](firmware/distillnet_model.h)

Knowledge distillation pipeline that compresses a **18,051-parameter Residual MLP Teacher** (`TeacherNet`, 70.5 KB FP32) into a **307-parameter INT8 Student MLP** (`StudentNet`, **452 bytes total**, **159.7x compression**) exported as a zero-dependency C99 header for **ESP32 / ARM Cortex-M0+** wireless sensor nodes.

Nodes run the student locally (`~0.18 ms`, `< 256 B` stack SRAM, zero `malloc`) to autonomously select CSMA/CA transmission backoff or deep sleep (`TX_IMMEDIATE`, `BACKOFF_MODERATE`, `DEFER_DEEP_SLEEP`) **without coordinator polling**.

> **First Milestone Achieved:** Quantified Teacher-Student accuracy gap **and** closed-loop energy savings per delivered packet across held-out IEEE 802.15.4 WSN episodes.

---

## Results (Held-Out Episodes)

Evaluated on **1,600 unseen slots** across **20 held-out episodes** (trained on 4,800 slots / 60 episodes; total 6,400 slots):

### 1. Teacher-Student Knowledge Distillation Gap

| Model | Accuracy | Macro F1 | Parameters | Footprint | Accuracy Gap vs Teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TeacherNet (ResMLP)** | 0.7900 | 0.7602 | 18,051 | 70.5 KB | — |
| **Distilled Student (FP32)** | **0.8044** | **0.7830** | 307 | 1.20 KB | **-1.44%** (beats teacher) |
| **Distilled Student (INT8 C99)** | **0.8025** | **0.7829** | 307 | **452 B** | **-1.25%** (159.7x smaller) |
| Scratch Student (No KD) | 0.8025 | 0.7760 | 307 | 1.20 KB | -1.25% |

> **Why did the distilled student outperform the teacher?** Soft targets from `TeacherNet` act as an implicit regularizer (dark knowledge across all three backoff classes), preventing overfitting on noisy channel transitions and improving Macro F1 from `0.7760` (scratch) to **`0.7829` (distilled INT8)**.

### 2. Energy per Delivered Packet

| Policy | Polling Required | PDR | Energy / Delivered Packet | Savings vs Polling |
| --- | :---: | ---: | ---: | ---: |
| Coordinator Polling Baseline | Yes | 0.774 | 0.6588 mJ | 0.0% |
| Teacher Policy (Upper Bound) | No (ref) | 0.845 | 0.3647 mJ | +44.6% |
| Distilled Student (FP32, On-Node) | No | 0.848 | 0.3607 mJ | +45.3% |
| **Distilled Student (INT8, On-Node)** | **No** | **0.846** | **0.3617 mJ** | **+45.1%** |
| Scratch Student (No KD, On-Node) | No | 0.848 | 0.3604 mJ | +45.3% |

![Accuracy vs Footprint](reports/accuracy_footprint.png)

![Energy per Delivered Packet](reports/energy_per_packet.png)

![INT8 Student Confusion Matrix](reports/confusion_matrix.png)

---

## Architecture

See [`docs/architecture.md`](docs/architecture.md) and [`docs/model_card.md`](docs/model_card.md) for mathematical details and embedded constraints.

```mermaid
flowchart LR
    A["8 Local Node Telemetry Features<br/>(RSSI, SNR, CCA, Queue, Retries, Trend, Vbat, Inter-TX)"] --> B["TeacherNet (ResMLP)<br/>18,051 params / 70.5 KB"]
    B -->|"Soft logits (T=3.0, alpha=0.7)"| C["StudentNet (MLP 8-16-8-3)<br/>307 params / 1.20 KB FP32"]
    C --> D["Symmetric INT8 PTQ<br/>452 B total"]
    D --> E["distillnet_model.h (C99)<br/>ESP32 / Cortex-M0+"]
    D --> F["FastAPI /predict"]
    E --> G["Autonomous CSMA/CA Backoff<br/>BE=2 | BE=4 | BE=6 Deep Sleep"]
```

---

## Quickstart

```bash
# 1. Install
uv venv --python 3.12
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

# 2. Generate dataset, train TeacherNet, distill StudentNet, and INT8 quantize
uv run distillnet-train --n-episodes 80 --slots-per-episode 80

# 3. Export zero-dependency C99 TinyML header
uv run distillnet-export

# 4. Evaluate energy savings & generate diagnostic plots
uv run distillnet-evaluate

# 5. Run tests & lint
uv run pytest --cov=distillnet_edge --cov-report=term-missing
uv run ruff check .

# 6. Serve FastAPI simulation API
uv run distillnet-serve
# Open http://localhost:8001/docs
```

### Embedded Deployment (`firmware/`)

- [`firmware/distillnet_model.h`](firmware/distillnet_model.h) — Generated standalone C99 header (`452 B` weights + scaler + inline inference).
- [`firmware/esp32_backoff_node.ino`](firmware/esp32_backoff_node.ino) — ESP32 Arduino sketch with `esp_light_sleep_start()` on `DEFER_DEEP_SLEEP`.
- [`firmware/cortex_m0_backoff.c`](firmware/cortex_m0_backoff.c) — Bare-metal / FreeRTOS ARM Cortex-M0+ inference example.
