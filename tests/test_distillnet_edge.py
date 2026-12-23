"""Unit and integration tests for DistillNet-Edge."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from distillnet_edge.api import create_app, load_quantized_model
from distillnet_edge.config import ACTION_BE, ACTION_NAMES, FEATURE_COLUMNS
from distillnet_edge.distill import split_episodes, train_and_distill
from distillnet_edge.evaluate import evaluate_energy_and_reports
from distillnet_edge.export_c import export_c_header, render_c99_header
from distillnet_edge.models import StudentNet, TeacherNet, count_parameters, quantize_student_int8
from distillnet_edge.simulator import EdgeSimConfig, generate_edge_dataset


def test_dataset_deterministic_and_valid() -> None:
    cfg = EdgeSimConfig(n_episodes=8, slots_per_episode=25, seed=7)
    df1 = generate_edge_dataset(cfg)
    df2 = generate_edge_dataset(cfg)
    pd.testing.assert_frame_equal(df1, df2)
    assert set(df1["best_action"].unique()).issubset({0, 1, 2})
    assert df1[FEATURE_COLUMNS].notna().all().all()


def test_episode_split_has_zero_overlap() -> None:
    df = generate_edge_dataset(EdgeSimConfig(n_episodes=16, slots_per_episode=20, seed=42))
    train_df, test_df = split_episodes(df, test_size=0.25, seed=42)
    assert set(train_df["episode_id"]).isdisjoint(set(test_df["episode_id"]))


def test_teacher_larger_than_student_and_quantization_bounds() -> None:
    teacher = TeacherNet()
    student = StudentNet()
    assert count_parameters(teacher) > count_parameters(student) * 50

    mean = np.zeros(len(FEATURE_COLUMNS), dtype=np.float32)
    std = np.ones(len(FEATURE_COLUMNS), dtype=np.float32)
    q_model = quantize_student_int8(student, mean=mean, std=std)
    assert q_model.weight_bytes < 1024

    x = np.random.default_rng(0).normal(size=(10, len(FEATURE_COLUMNS))).astype(np.float32)
    with torch.no_grad():
        fp_logits = student(torch.from_numpy(x)).numpy()
    q_logits = q_model.predict_logits(x)
    assert np.allclose(fp_logits, q_logits, atol=0.15)


def test_end_to_end_distill_export_energy_and_api(tmp_path: Path) -> None:
    df = generate_edge_dataset(EdgeSimConfig(n_episodes=24, slots_per_episode=35, seed=42))
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    summary = train_and_distill(
        df=df,
        model_dir=model_dir,
        report_dir=report_dir,
        teacher_epochs=30,
        student_epochs=35,
        seed=42,
    )

    d = summary["distillation"]
    assert d["teacher"]["accuracy"] > 0.65
    assert d["student_distilled_int8"]["accuracy"] > 0.63
    assert d["student_distilled_int8"]["int8_total_bytes"] < 1024

    # Export C99 header and verify structure
    header_path = export_c_header(
        model_json=model_dir / "quantized_student.json",
        output_header=tmp_path / "distillnet_model.h",
    )
    header_txt = header_path.read_text(encoding="utf-8")
    assert "distillnet_predict_backoff" in header_txt
    assert re.search(r"DISTILLNET_W0\[", header_txt)
    assert (
        "render_c99_header"
        and len(render_c99_header(load_quantized_model(str(model_dir / "quantized_student.json"))))
        > 500
    )

    # Evaluate energy savings vs polling
    eval_metrics = evaluate_energy_and_reports(report_dir=report_dir)
    e = eval_metrics["energy_evaluation"]
    assert (
        e["student_distilled_int8"]["energy_per_delivered_packet_mj"]
        < e["coordinator_polling_baseline"]["energy_per_delivered_packet_mj"]
    )
    assert (report_dir / "milestone_summary.md").exists()
    assert (report_dir / "accuracy_footprint.png").exists()
    assert (report_dir / "energy_per_packet.png").exists()
    assert (report_dir / "confusion_matrix.png").exists()

    # FastAPI endpoint check
    load_quantized_model.cache_clear()
    app = create_app(model_path=model_dir / "quantized_student.json")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/model-info").status_code == 200

    resp = client.post(
        "/predict",
        json={
            "rssi_dbm": -78.0,
            "snr_db": 4.0,
            "cca_busy_ratio": 0.45,
            "queue_fill_ratio": 0.35,
            "recent_retries": 0.6,
            "rssi_trend_db": -1.5,
            "battery_mv": 3080.0,
            "inter_tx_ms": 210.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action_id"] in ACTION_NAMES
    assert body["backoff_exponent"] == ACTION_BE[body["action_id"]]
    assert len(json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))) >= 2
