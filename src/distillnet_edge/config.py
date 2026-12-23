"""Hardware energy profiles, action space, and configuration for DistillNet-Edge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ACTION_NAMES: dict[int, str] = {
    0: "TX_IMMEDIATE",
    1: "BACKOFF_MODERATE",
    2: "DEFER_DEEP_SLEEP",
}

ACTION_BE: dict[int, int] = {
    0: 2,  # minimal CSMA backoff exponent
    1: 4,  # moderate CSMA backoff exponent
    2: 6,  # long defer + deep sleep until channel recovery
}

FEATURE_COLUMNS: list[str] = [
    "rssi_dbm",
    "snr_db",
    "cca_busy_ratio",
    "queue_fill_ratio",
    "recent_retries",
    "rssi_trend_db",
    "battery_mv",
    "inter_tx_ms",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "edge_telemetry.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIRMWARE_DIR = PROJECT_ROOT / "firmware"


@dataclass(frozen=True)
class RadioEnergyProfile:
    """Power and timing parameters modeled after IEEE 802.15.4 + Cortex-M0+ / ESP32-C3."""

    tx_power_mw: float = 52.2  # Radio TX active (~17.4 mA @ 3.0 V)
    rx_power_mw: float = 56.4  # Radio RX / CCA / polling listen (~18.8 mA @ 3.0 V)
    mcu_active_mw: float = 12.0  # MCU active (Cortex-M0+ / ESP32 active slot)
    sleep_power_mw: float = 0.03  # Deep sleep retention (~10 uA @ 3.0 V)
    packet_tx_ms: float = 2.6  # 64 B frame @ 250 kbps + turnaround
    ack_wait_ms: float = 0.86  # IEEE 802.15.4 ACK wait
    cca_ms: float = 0.128  # 8 symbol periods CCA
    polling_beacon_ms: float = 2.8  # Coordinator poll request + beacon listen overhead
    student_infer_ms: float = 0.18  # Local TinyML StudentNet inference on MCU
    teacher_offload_ms: float = 3.2  # Coordinator query/telemetry offload if Teacher runs remotely
