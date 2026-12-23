"""Knowledge distillation training pipeline for DistillNet-Edge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from distillnet_edge.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_REPORT_DIR,
    FEATURE_COLUMNS,
)
from distillnet_edge.models import (
    StudentNet,
    TeacherNet,
    count_parameters,
    quantize_student_int8,
)
from distillnet_edge.simulator import EdgeSimConfig, generate_edge_dataset


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_episodes(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Episode-grouped train/test split with zero temporal leakage."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df["best_action"], groups=df["episode_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def _train_supervised(
    model: torch.nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 64,
) -> None:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()


def _train_distilled_student(
    student: StudentNet,
    teacher: TeacherNet,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 60,
    lr: float = 4e-3,
    temperature: float = 3.0,
    alpha: float = 0.7,
    batch_size: int = 64,
) -> None:
    """Distill TeacherNet soft targets into StudentNet using KL + CE loss."""
    teacher.eval()
    with torch.no_grad():
        teacher_logits = teacher(torch.from_numpy(x_train))

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
            teacher_logits,
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    student.train()
    for _ in range(epochs):
        for xb, yb, t_logits in loader:
            opt.zero_grad()
            s_logits = student(xb)
            ce_loss = F.cross_entropy(s_logits, yb)
            kd_loss = F.kl_div(
                F.log_softmax(s_logits / temperature, dim=-1),
                F.softmax(t_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature**2)
            loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
            loss.backward()
            opt.step()
        sched.step()
    student.eval()


@torch.no_grad()
def _eval_pytorch(
    model: torch.nn.Module, x_norm: np.ndarray, y_true: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    logits = model(torch.from_numpy(x_norm))
    preds = logits.argmax(dim=-1).cpu().numpy()
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
    }, preds


def train_and_distill(
    df: pd.DataFrame,
    model_dir: Path = DEFAULT_MODEL_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    teacher_epochs: int = 55,
    student_epochs: int = 60,
    temperature: float = 3.0,
    alpha: float = 0.7,
    seed: int = 42,
) -> dict[str, Any]:
    """Train TeacherNet, Distilled StudentNet, Scratch StudentNet, and INT8 quantization."""
    _set_seed(seed)
    train_df, test_df = split_episodes(df, test_size=0.25, seed=seed)

    x_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["best_action"].to_numpy(dtype=np.int64)
    x_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["best_action"].to_numpy(dtype=np.int64)

    mean = x_train_raw.mean(axis=0)
    std = np.where(x_train_raw.std(axis=0) < 1e-6, 1.0, x_train_raw.std(axis=0))

    x_train = ((x_train_raw - mean) / std).astype(np.float32)
    x_test = ((x_test_raw - mean) / std).astype(np.float32)

    teacher = TeacherNet(in_features=len(FEATURE_COLUMNS), num_classes=3)
    _train_supervised(teacher, x_train, y_train, epochs=teacher_epochs, lr=2e-3)

    student_distilled = StudentNet(in_features=len(FEATURE_COLUMNS), num_classes=3)
    _train_distilled_student(
        student_distilled,
        teacher,
        x_train,
        y_train,
        epochs=student_epochs,
        temperature=temperature,
        alpha=alpha,
    )

    student_scratch = StudentNet(in_features=len(FEATURE_COLUMNS), num_classes=3)
    _train_supervised(student_scratch, x_train, y_train, epochs=student_epochs, lr=3e-3)

    quantized_student = quantize_student_int8(student_distilled, mean=mean, std=std)

    teacher_metrics, pred_teacher = _eval_pytorch(teacher, x_test, y_test)
    distilled_metrics, pred_distilled = _eval_pytorch(student_distilled, x_test, y_test)
    scratch_metrics, pred_scratch = _eval_pytorch(student_scratch, x_test, y_test)

    pred_int8 = quantized_student.predict(x_test_raw)
    int8_metrics = {
        "accuracy": float(accuracy_score(y_test, pred_int8)),
        "macro_f1": float(f1_score(y_test, pred_int8, average="macro")),
    }

    t_params = count_parameters(teacher)
    s_params = count_parameters(student_distilled)

    summary: dict[str, Any] = {
        "dataset": {
            "total_slots": int(len(df)),
            "train_slots": int(len(train_df)),
            "test_slots": int(len(test_df)),
            "train_episodes": int(train_df["episode_id"].nunique()),
            "test_episodes": int(test_df["episode_id"].nunique()),
        },
        "distillation": {
            "temperature": temperature,
            "alpha": alpha,
            "teacher": {
                **teacher_metrics,
                "params": t_params,
                "fp32_bytes": t_params * 4,
            },
            "student_distilled_fp32": {
                **distilled_metrics,
                "params": s_params,
                "fp32_bytes": s_params * 4,
            },
            "student_distilled_int8": {
                **int8_metrics,
                "params": s_params,
                "int8_total_bytes": quantized_student.weight_bytes,
            },
            "student_scratch_fp32": {
                **scratch_metrics,
                "params": s_params,
                "fp32_bytes": s_params * 4,
            },
            "accuracy_gap_fp32_pct": float(
                (teacher_metrics["accuracy"] - distilled_metrics["accuracy"]) * 100.0
            ),
            "accuracy_gap_int8_pct": float(
                (teacher_metrics["accuracy"] - int8_metrics["accuracy"]) * 100.0
            ),
            "kd_gain_over_scratch_pct": float(
                (distilled_metrics["accuracy"] - scratch_metrics["accuracy"]) * 100.0
            ),
            "compression_ratio_x": float((t_params * 4) / quantized_student.weight_bytes),
        },
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "teacher_state": teacher.state_dict(),
            "student_state": student_distilled.state_dict(),
            "scratch_state": student_scratch.state_dict(),
            "mean": mean,
            "std": std,
        },
        model_dir / "distillnet_checkpoints.pt",
    )
    (model_dir / "quantized_student.json").write_text(
        json.dumps(quantized_student.to_dict(), indent=2), encoding="utf-8"
    )

    test_out = test_df.copy()
    test_out["pred_teacher"] = pred_teacher
    test_out["pred_student_fp32"] = pred_distilled
    test_out["pred_student_int8"] = pred_int8
    test_out["pred_student_scratch"] = pred_scratch
    test_out.to_csv(report_dir / "test_predictions.csv", index=False)

    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & distill DistillNet-Edge models.")
    parser.add_argument("--n-episodes", type=int, default=80)
    parser.add_argument("--slots-per-episode", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_edge_dataset(
        EdgeSimConfig(
            n_episodes=args.n_episodes,
            slots_per_episode=args.slots_per_episode,
            seed=args.seed,
        )
    )
    DEFAULT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_DATA_PATH, index=False)

    summary = train_and_distill(
        df=df,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        temperature=args.temperature,
        alpha=args.alpha,
        seed=args.seed,
    )
    d = summary["distillation"]
    print(
        f"Teacher Acc={d['teacher']['accuracy']:.4f} ({d['teacher']['params']} params) | "
        f"Distilled INT8 Student Acc={d['student_distilled_int8']['accuracy']:.4f} "
        f"({d['student_distilled_int8']['int8_total_bytes']} B, gap={d['accuracy_gap_int8_pct']:+.2f}%)"
    )


if __name__ == "__main__":
    main()
