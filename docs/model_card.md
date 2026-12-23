# Model Card — DistillNet-Edge

## Intended Use
Research and prototyping of ultra-compact TinyML policies enabling autonomous CSMA/CA transmission backoff on battery-powered IEEE 802.15.4 / ESP32 / Cortex-M0+ sensor nodes.

## Training & Evaluation Data
- **Simulated Episodes:** 80 episodes $\times$ 80 slots (6,400 total; 4,800 train / 1,600 held-out test).
- **Split:** `GroupShuffleSplit` on `episode_id` (zero temporal overlap).
- **Energy Model:** IEEE 802.15.4 active TX (`52.2 mW`), RX/CCA/polling (`56.4 mW`), MCU active (`12.0 mW`), deep sleep (`0.03 mW`).

## Limitations
1. **Radio Calibration:** Energy figures depend on hardware transceiver currents (modeled after CC2420 / ESP32-C3 class radios) and should be validated with an oscilloscope or power profiler (e.g., Nordic PPK2).
2. **Dynamic Topologies:** Training uses 6–28 contending nodes; much denser networks require retraining with expanded queue/backoff regimes.
3. **Hard-Coded Scaler:** Feature mean/std are baked into `distillnet_model.h` at export time; changing sensor hardware or RSSI offsets requires re-running `distillnet-export`.
