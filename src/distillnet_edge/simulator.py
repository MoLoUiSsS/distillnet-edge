"""WSN node MAC/PHY energy & backoff decision simulator for DistillNet-Edge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import erfc

from distillnet_edge.config import ACTION_NAMES, RadioEnergyProfile


def _qfunc(x: float) -> float:
    return float(0.5 * erfc(x / np.sqrt(2.0)))


def _slot_delivery_prob(
    sinr_db: float, cca_busy: float, max_retries: int = 3
) -> tuple[float, float]:
    """Compute per-attempt delivery probability and expected retries in IEEE 802.15.4."""
    sinr_lin = max(10.0 ** (sinr_db / 10.0), 1e-6)
    ber = float(np.clip(_qfunc(np.sqrt(4.0 * sinr_lin)), 1e-9, 0.5))
    p_phy = float((1.0 - ber) ** (79 * 8))
    p_cca_fail = float(np.clip(cca_busy**4, 0.0, 0.95))
    p_attempt = float(np.clip(p_phy * (1.0 - p_cca_fail) * (1.0 - 0.35 * cca_busy), 0.0, 1.0))

    p_deliver = 1.0 - (1.0 - p_attempt) ** (max_retries + 1)
    exp_tx = 0.0
    fail_p = 1.0
    for _ in range(max_retries + 1):
        exp_tx += fail_p
        fail_p *= 1.0 - p_attempt
    return float(np.clip(p_deliver, 0.0, 1.0)), float(max(0.0, exp_tx - 1.0))


def simulate_slot_action_outcome(
    sinr_now_db: float,
    cca_now: float,
    sinr_future_db: float,
    cca_future: float,
    queue_fill: float,
    action: int,
    with_polling: bool,
    energy: RadioEnergyProfile,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, bool]:
    """Evaluate energy (mJ) and packet delivery for a candidate backoff action.

    - Action 0 (`TX_IMMEDIATE`): transmits immediately against ``(sinr_now_db, cca_now)``.
    - Action 1 (`BACKOFF_MODERATE`): sleeps ~12 ms (BE=4), sees partially relaxed contention.
    - Action 2 (`DEFER_DEEP_SLEEP`): sleeps ~90 ms (BE=6 / deep sleep), transmits against
      ``(sinr_future_db, cca_future)`` when interference bursts typically subside,
      unless queue is critically full (buffer overflow penalty).
    """
    if action == 0:
        eff_sinr = sinr_now_db
        eff_cca = cca_now
        sleep_ms = 0.0
        overflow_drop = 0.0
    elif action == 1:
        eff_sinr = 0.55 * sinr_now_db + 0.45 * sinr_future_db
        eff_cca = max(0.02, 0.65 * cca_now + 0.35 * cca_future - 0.06)
        sleep_ms = 12.0
        overflow_drop = 0.05 if queue_fill > 0.90 else 0.0
    else:
        eff_sinr = sinr_future_db
        eff_cca = max(0.02, cca_future * 0.85)
        sleep_ms = 90.0
        # Deferring when queue is nearly full risks tail-drop overflow
        overflow_drop = float(np.clip((queue_fill - 0.72) * 1.4, 0.0, 0.75))

    p_deliv, exp_retries = _slot_delivery_prob(eff_sinr, eff_cca)
    p_deliv *= 1.0 - overflow_drop

    # Energy calculation in millijoules (mW * ms = uJ -> / 1000 = mJ)
    n_attempts = 1.0 + exp_retries
    tx_energy_mj = n_attempts * (energy.tx_power_mw * energy.packet_tx_ms) / 1000.0
    rx_ack_cca_mj = (
        n_attempts
        * (energy.rx_power_mw * (energy.cca_ms * (1.0 + 2.0 * eff_cca) + energy.ack_wait_ms))
        / 1000.0
    )
    sleep_energy_mj = (energy.sleep_power_mw * sleep_ms) / 1000.0
    poll_energy_mj = (
        (energy.rx_power_mw * energy.polling_beacon_ms) / 1000.0 if with_polling else 0.0
    )
    infer_energy_mj = (
        0.0 if with_polling else (energy.mcu_active_mw * energy.student_infer_ms) / 1000.0
    )

    total_energy_mj = (
        tx_energy_mj + rx_ack_cca_mj + sleep_energy_mj + poll_energy_mj + infer_energy_mj
    )

    delivered = p_deliv >= 0.5 if rng is None else bool(rng.random() < p_deliv)

    return float(total_energy_mj), float(p_deliv), delivered


@dataclass(frozen=True)
class EdgeSimConfig:
    n_episodes: int = 80
    slots_per_episode: int = 80
    seed: int = 42


def generate_edge_dataset(
    cfg: EdgeSimConfig | None = None,
    energy: RadioEnergyProfile | None = None,
) -> pd.DataFrame:
    """Generate realistic local-node telemetry episodes with optimal backoff labels."""
    cfg = cfg or EdgeSimConfig()
    energy = energy or RadioEnergyProfile()
    rng = np.random.default_rng(cfg.seed)

    rows: list[dict[str, float | int | str]] = []
    for ep in range(cfg.n_episodes):
        n_nodes = int(rng.integers(6, 28))
        base_distance = float(rng.uniform(14.0, 40.0))
        rssi_baseline = -40.2 - 28.5 * np.log10(base_distance)
        shadowing = float(rng.normal(0.0, 2.5))
        interf_burst = int(rng.random() < 0.25)
        queue_fill = float(rng.uniform(0.05, 0.35))
        recent_retries = 0.2
        battery_mv = float(rng.uniform(2850.0, 3250.0))
        prev_rssi = rssi_baseline + shadowing

        # Pre-generate episode channel trajectory so defer action sees future state t+1
        traj_sinr: list[float] = []
        traj_cca: list[float] = []
        traj_rssi: list[float] = []
        for _ in range(cfg.slots_per_episode + 1):
            shadowing = 0.78 * shadowing + float(rng.normal(0.0, 1.8))
            if interf_burst == 0:
                if rng.random() < 0.12:
                    interf_burst = 1
            elif rng.random() < 0.42:
                interf_burst = 0

            rssi_dbm = rssi_baseline + shadowing + float(rng.normal(0.0, 1.0))
            noise_mw = 10.0 ** (-100.0 / 10.0)
            interf_mw = (10.0 ** (-74.0 / 10.0)) if interf_burst else 0.0
            noise_dbm = 10.0 * np.log10(noise_mw + interf_mw)
            sinr_db = float(rssi_dbm - noise_dbm)
            cca_busy = float(
                np.clip(
                    0.08
                    + 0.014 * n_nodes
                    + (0.42 if interf_burst else 0.0)
                    + rng.normal(0.0, 0.04),
                    0.02,
                    0.95,
                )
            )
            traj_rssi.append(float(rssi_dbm))
            traj_sinr.append(sinr_db)
            traj_cca.append(cca_busy)

        for slot in range(cfg.slots_per_episode):
            rssi_now = traj_rssi[slot]
            sinr_now = traj_sinr[slot]
            cca_now = traj_cca[slot]
            sinr_next = traj_sinr[slot + 1]
            cca_next = traj_cca[slot + 1]

            rssi_trend = float(rssi_now - prev_rssi)
            prev_rssi = rssi_now
            inter_tx_ms = float(np.clip(rng.exponential(220.0), 20.0, 1500.0))
            queue_fill = float(np.clip(queue_fill + rng.normal(0.02, 0.12), 0.02, 0.98))

            # Evaluate expected energy-per-delivered-packet utility for each action
            action_scores: list[float] = []
            for act in (0, 1, 2):
                e_mj, p_del, _ = simulate_slot_action_outcome(
                    sinr_now_db=sinr_now,
                    cca_now=cca_now,
                    sinr_future_db=sinr_next,
                    cca_future=cca_next,
                    queue_fill=queue_fill,
                    action=act,
                    with_polling=False,
                    energy=energy,
                    rng=None,
                )
                # Objective: minimize expected mJ per delivered packet (+ penalty for low reliability)
                cost_per_delivered = e_mj / max(p_del, 0.08) + (0.55 if p_del < 0.70 else 0.0)
                action_scores.append(cost_per_delivered)

            best_action = int(np.argmin(action_scores))
            _, p_best, _ = simulate_slot_action_outcome(
                sinr_now, cca_now, sinr_next, cca_next, queue_fill, best_action, False, energy, None
            )
            recent_retries = float(0.65 * recent_retries + 0.35 * (1.0 - p_best) * 3.0)
            battery_mv = float(max(2400.0, battery_mv - 0.03))

            rows.append(
                {
                    "episode_id": ep,
                    "slot": slot,
                    "n_nodes": n_nodes,
                    "rssi_dbm": rssi_now,
                    "snr_db": sinr_now,
                    "cca_busy_ratio": cca_now,
                    "queue_fill_ratio": queue_fill,
                    "recent_retries": recent_retries,
                    "rssi_trend_db": rssi_trend,
                    "battery_mv": battery_mv,
                    "inter_tx_ms": inter_tx_ms,
                    "sinr_future_db": sinr_next,
                    "cca_future": cca_next,
                    "best_action": best_action,
                    "best_action_name": ACTION_NAMES[best_action],
                }
            )

    return pd.DataFrame(rows)
