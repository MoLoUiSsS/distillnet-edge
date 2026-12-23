# DistillNet-Edge Architecture

## 1. Local Action Space (No Coordinator Polling)
Each sensor node reads 8 local telemetry signals (`rssi_dbm`, `snr_db`, `cca_busy_ratio`, `queue_fill_ratio`, `recent_retries`, `rssi_trend_db`, `battery_mv`, `inter_tx_ms`) and selects one of three CSMA/CA backoff actions:
- `0 — TX_IMMEDIATE` (`BE=2`): Transmit immediately against the current channel state.
- `1 — BACKOFF_MODERATE` (`BE=4`): Sleep `12 ms` and retry under partially relaxed contention.
- `2 — DEFER_DEEP_SLEEP` (`BE=6`): Enter deep sleep (`90 ms`) until co-channel interference bursts subside (avoided when queue occupancy risks tail-drop overflow).

## 2. Knowledge Distillation Objective
`TeacherNet` is a 2-block Residual MLP (`width=64`, LayerNorm + SiLU, **18,051 params**). `StudentNet` is a compact MLP (`8 → 16 → 8 → 3`, ReLU, **307 params**).

Distillation minimizes a convex combination of hard-label cross-entropy and temperature-scaled KL divergence:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\text{CE}(z_s, y) + \alpha\,T^2\,\text{KL}\!\left(\sigma\!\left(\frac{z_s}{T}\right) \,\middle\|\, \sigma\!\left(\frac{z_t}{T}\right)\right)$$

with default hyperparameters $T = 3.0$ and $\alpha = 0.7$.

## 3. Symmetric Per-Tensor INT8 Post-Training Quantization
For each `Linear` layer weight matrix $W$:
$$s = \frac{\max(|W|)}{127}, \qquad W_q = \text{clip}\!\left(\text{round}\!\left(\frac{W}{s}\right), -127, 127\right) \in \mathbb{Z}_8$$

Total serialized footprint (`W_q` + `float32` biases + scaler mean/std): **452 bytes** (`159.7x` smaller than FP32 `TeacherNet`).

## 4. C99 Zero-Allocation Runtime (`firmware/distillnet_model.h`)
- No `malloc` or dynamic buffers.
- Peak stack SRAM `< 256 bytes`.
- Estimated inference latency `~0.18 ms` on Cortex-M0+ / ESP32.
