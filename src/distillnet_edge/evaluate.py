"""Milestone evaluator: Teacher-Student accuracy gap & energy per delivered packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from distillnet_edge.config import ACTION_NAMES, DEFAULT_REPORT_DIR, RadioEnergyProfile
from distillnet_edge.simulator import simulate_slot_action_outcome

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def simulate_policy_energy(
    pred_df: pd.DataFrame,
    actions: np.ndarray,
    with_polling: bool,
    energy: RadioEnergyProfile | None = None,
    seed: int = 123,
) -> dict[str, float]:
    """Run closed-loop energy & PDR evaluation across held-out WSN slots."""
    energy = energy or RadioEnergyProfile()
    rng = np.random.default_rng(seed)

    total_energy_mj = 0.0
    total_delivered = 0
    total_attempts = len(pred_df)
    defer_count = 0

    for idx, row in enumerate(pred_df.itertuples(index=False)):
        act = int(actions[idx])
        if act == 2:
            defer_count += 1
        e_mj, _, delivered = simulate_slot_action_outcome(
            sinr_now_db=float(row.snr_db),
            cca_now=float(row.cca_busy_ratio),
            sinr_future_db=float(row.sinr_future_db),
            cca_future=float(row.cca_future),
            queue_fill=float(row.queue_fill_ratio),
            action=act,
            with_polling=with_polling,
            energy=energy,
            rng=rng,
        )
        total_energy_mj += e_mj
        if delivered:
            total_delivered += 1

    pdr = total_delivered / max(total_attempts, 1)
    mj_per_pkt = total_energy_mj / max(total_delivered, 1)
    return {
        "total_slots": int(total_attempts),
        "delivered_packets": int(total_delivered),
        "pdr": float(pdr),
        "total_energy_mj": float(total_energy_mj),
        "energy_per_delivered_packet_mj": float(mj_per_pkt),
        "defer_rate": float(defer_count / max(total_attempts, 1)),
    }


def evaluate_energy_and_reports(report_dir: Path = DEFAULT_REPORT_DIR) -> dict[str, Any]:
    """Evaluate all policies and write milestone summary table + figures."""
    pred_path = report_dir / "test_predictions.csv"
    metrics_path = report_dir / "metrics.json"
    if not pred_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Missing test_predictions.csv or metrics.json; run distillnet-train first."
        )

    pred_df = pd.read_csv(pred_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Baseline 1: Coordinator Polling always uses immediate TX + coordinator polling overhead
    polling_actions = np.zeros(len(pred_df), dtype=int)
    res_polling = simulate_policy_energy(pred_df, polling_actions, with_polling=True, seed=101)

    # Teacher (offloaded / coordinator-assisted) vs Local Autonomous Students (zero polling)
    res_teacher_local = simulate_policy_energy(
        pred_df, pred_df["pred_teacher"].to_numpy(dtype=int), with_polling=False, seed=102
    )
    res_student_fp32 = simulate_policy_energy(
        pred_df, pred_df["pred_student_fp32"].to_numpy(dtype=int), with_polling=False, seed=103
    )
    res_student_int8 = simulate_policy_energy(
        pred_df, pred_df["pred_student_int8"].to_numpy(dtype=int), with_polling=False, seed=104
    )
    res_student_scratch = simulate_policy_energy(
        pred_df, pred_df["pred_student_scratch"].to_numpy(dtype=int), with_polling=False, seed=105
    )

    base_e = res_polling["energy_per_delivered_packet_mj"]
    for res in (res_teacher_local, res_student_fp32, res_student_int8, res_student_scratch):
        res["energy_savings_vs_polling_pct"] = float(
            100.0 * (base_e - res["energy_per_delivered_packet_mj"]) / max(base_e, 1e-9)
        )
    res_polling["energy_savings_vs_polling_pct"] = 0.0

    energy_results = {
        "coordinator_polling_baseline": res_polling,
        "teacher_policy": res_teacher_local,
        "student_distilled_fp32": res_student_fp32,
        "student_distilled_int8": res_student_int8,
        "student_scratch_fp32": res_student_scratch,
    }
    metrics["energy_evaluation"] = energy_results
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Write markdown milestone report
    d = metrics["distillation"]
    md = [
        "## Teacher-Student Knowledge Distillation Gap\n\n",
        "| Model | Accuracy | Macro F1 | Parameters | Footprint | Accuracy Gap vs Teacher |\n",
        "| --- | ---: | ---: | ---: | ---: | ---: |\n",
        f"| TeacherNet (ResMLP) | {d['teacher']['accuracy']:.4f} | {d['teacher']['macro_f1']:.4f} | {d['teacher']['params']:,} | {d['teacher']['fp32_bytes'] / 1024:.1f} KB | — |\n",
        f"| Distilled Student (FP32) | {d['student_distilled_fp32']['accuracy']:.4f} | {d['student_distilled_fp32']['macro_f1']:.4f} | {d['student_distilled_fp32']['params']:,} | {d['student_distilled_fp32']['fp32_bytes'] / 1024:.2f} KB | {d['accuracy_gap_fp32_pct']:+.2f}% |\n",
        f"| Distilled Student (INT8 C99) | {d['student_distilled_int8']['accuracy']:.4f} | {d['student_distilled_int8']['macro_f1']:.4f} | {d['student_distilled_int8']['params']:,} | {d['student_distilled_int8']['int8_total_bytes']} B | {d['accuracy_gap_int8_pct']:+.2f}% |\n",
        f"| Scratch Student (No KD) | {d['student_scratch_fp32']['accuracy']:.4f} | {d['student_scratch_fp32']['macro_f1']:.4f} | {d['student_scratch_fp32']['params']:,} | {d['student_scratch_fp32']['fp32_bytes'] / 1024:.2f} KB | {(d['teacher']['accuracy'] - d['student_scratch_fp32']['accuracy']) * 100:+.2f}% |\n\n",
        "## Energy per Delivered Packet (Held-Out WSN Episodes)\n\n",
        "| Policy | Polling Required | PDR | Energy / Delivered Packet | Savings vs Polling |\n",
        "| --- | :---: | ---: | ---: | ---: |\n",
        f"| Coordinator Polling Baseline | Yes | {res_polling['pdr']:.3f} | {res_polling['energy_per_delivered_packet_mj']:.4f} mJ | 0.0% |\n",
        f"| Teacher Policy (Upper Bound) | No (ref) | {res_teacher_local['pdr']:.3f} | {res_teacher_local['energy_per_delivered_packet_mj']:.4f} mJ | {res_teacher_local['energy_savings_vs_polling_pct']:+.1f}% |\n",
        f"| Distilled Student (FP32, On-Node) | No | {res_student_fp32['pdr']:.3f} | {res_student_fp32['energy_per_delivered_packet_mj']:.4f} mJ | {res_student_fp32['energy_savings_vs_polling_pct']:+.1f}% |\n",
        f"| Distilled Student (INT8, On-Node) | No | {res_student_int8['pdr']:.3f} | {res_student_int8['energy_per_delivered_packet_mj']:.4f} mJ | {res_student_int8['energy_savings_vs_polling_pct']:+.1f}% |\n",
        f"| Scratch Student (No KD, On-Node) | No | {res_student_scratch['pdr']:.3f} | {res_student_scratch['energy_per_delivered_packet_mj']:.4f} mJ | {res_student_scratch['energy_savings_vs_polling_pct']:+.1f}% |\n",
    ]
    (report_dir / "milestone_summary.md").write_text("".join(md), encoding="utf-8")

    # Plot 1: Accuracy vs Memory Footprint
    _plot_accuracy_footprint(d, report_dir / "accuracy_footprint.png")
    # Plot 2: Energy per delivered packet
    _plot_energy_bar(energy_results, report_dir / "energy_per_packet.png")
    # Plot 3: INT8 Student confusion matrix
    _plot_confusion_matrix(pred_df, report_dir / "confusion_matrix.png")

    return metrics


def _plot_accuracy_footprint(d: dict[str, Any], out_path: Path) -> None:
    labels = ["Teacher\n(ResMLP)", "Distilled\n(FP32)", "Distilled\n(INT8)", "Scratch\n(No KD)"]
    accs = [
        d["teacher"]["accuracy"] * 100.0,
        d["student_distilled_fp32"]["accuracy"] * 100.0,
        d["student_distilled_int8"]["accuracy"] * 100.0,
        d["student_scratch_fp32"]["accuracy"] * 100.0,
    ]
    sizes_kb = [
        d["teacher"]["fp32_bytes"] / 1024.0,
        d["student_distilled_fp32"]["fp32_bytes"] / 1024.0,
        d["student_distilled_int8"]["int8_total_bytes"] / 1024.0,
        d["student_scratch_fp32"]["fp32_bytes"] / 1024.0,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    colors = ["#2b6cb0", "#2f855a", "#38a169", "#a0aec0"]
    bars1 = ax1.bar(labels, accs, color=colors)
    ax1.set_ylabel("Held-Out Backoff Accuracy (%)")
    ax1.set_ylim(max(50.0, min(accs) - 8.0), 100.0)
    ax1.set_title("Teacher-Student Accuracy Gap")
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, accs, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)

    bars2 = ax2.bar(labels, sizes_kb, color=colors)
    ax2.set_yscale("log")
    ax2.set_ylabel("Model Weight Footprint (KB, log scale)")
    ax2.set_title(f"Memory Compression ({d['compression_ratio_x']:.0f}x Smaller)")
    ax2.grid(axis="y", alpha=0.25)
    for b, v in zip(bars2, sizes_kb, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f} KB", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_energy_bar(energy_results: dict[str, dict[str, float]], out_path: Path) -> None:
    keys = [
        ("coordinator_polling_baseline", "Coordinator\nPolling"),
        ("student_scratch_fp32", "Scratch Student\n(No KD)"),
        ("student_distilled_fp32", "Distilled\n(FP32)"),
        ("student_distilled_int8", "Distilled\n(INT8 TinyML)"),
        ("teacher_policy", "Teacher\n(Upper Bound)"),
    ]
    labels = [lbl for _, lbl in keys]
    energies = [energy_results[k]["energy_per_delivered_packet_mj"] for k, _ in keys]
    pdrs = [energy_results[k]["pdr"] * 100.0 for k, _ in keys]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.4), dpi=160)
    colors = ["#e53e3e", "#a0aec0", "#3182ce", "#2f855a", "#2c5282"]
    bars = ax1.bar(labels, energies, color=colors, width=0.55)
    ax1.set_ylabel("Energy per Delivered Packet (mJ)")
    ax1.set_title("Autonomous TinyML Backoff vs Coordinator Polling")
    ax1.grid(axis="y", alpha=0.25)

    for b, e, pdr in zip(bars, energies, pdrs, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            e + 0.005,
            f"{e:.3f} mJ\n(PDR {pdr:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_ylim(0, max(energies) * 1.24)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(pred_df: pd.DataFrame, out_path: Path) -> None:
    cm = confusion_matrix(pred_df["best_action"], pred_df["pred_student_int8"], labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[ACTION_NAMES[0], ACTION_NAMES[1], ACTION_NAMES[2]],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Distilled INT8 Student Confusion Matrix")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DistillNet-Edge energy & accuracy gap.")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    evaluate_energy_and_reports(args.report_dir)
    print((args.report_dir / "milestone_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
