"""Teacher, TinyML Student, and INT8 Quantized Student architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TeacherNet(nn.Module):
    """High-capacity residual MLP teacher (~17.4K params, coordinator/cloud scale)."""

    def __init__(self, in_features: int = 8, num_classes: int = 3, width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(width),
            _ResidualBlock(width),
        )
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)))


class StudentNet(nn.Module):
    """Ultra-compact TinyML MLP student (8 -> 16 -> 8 -> 3, 307 parameters)."""

    def __init__(self, in_features: int = 8, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class QuantizedLinearLayer:
    """Symmetric per-tensor INT8 quantized Linear layer weights."""

    weight_q: np.ndarray  # int8 shape (out_features, in_features)
    bias_f32: np.ndarray  # float32 shape (out_features,)
    scale: float

    def forward(self, x: np.ndarray, relu: bool) -> np.ndarray:
        # Dequantize-free integer MAC simulation: W_q * scale * x + b
        w_deq = self.weight_q.astype(np.float32) * self.scale
        out = x @ w_deq.T + self.bias_f32
        if relu:
            out = np.maximum(out, 0.0)
        return out


@dataclass
class QuantizedStudentModel:
    """Deployment-ready INT8 TinyML model matching C99 embedded inference."""

    mean: np.ndarray
    std: np.ndarray
    layers: list[QuantizedLinearLayer]

    @property
    def weight_bytes(self) -> int:
        w_bytes = sum(layer.weight_q.size for layer in self.layers)
        b_bytes = sum(layer.bias_f32.size * 4 for layer in self.layers)
        scaler_bytes = (self.mean.size + self.std.size) * 4
        return int(w_bytes + b_bytes + scaler_bytes)

    def predict_logits(self, raw_x: np.ndarray) -> np.ndarray:
        x = ((raw_x.astype(np.float32) - self.mean) / self.std).astype(np.float32)
        for idx, layer in enumerate(self.layers):
            x = layer.forward(x, relu=(idx < len(self.layers) - 1))
        return x

    def predict(self, raw_x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_logits(raw_x), axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "layers": [
                {
                    "weight_q": layer.weight_q.tolist(),
                    "bias_f32": layer.bias_f32.tolist(),
                    "scale": float(layer.scale),
                }
                for layer in self.layers
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizedStudentModel:
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            layers=[
                QuantizedLinearLayer(
                    weight_q=np.asarray(layer["weight_q"], dtype=np.int8),
                    bias_f32=np.asarray(layer["bias_f32"], dtype=np.float32),
                    scale=float(layer["scale"]),
                )
                for layer in data["layers"]
            ],
        )


def quantize_student_int8(
    student: StudentNet,
    mean: np.ndarray,
    std: np.ndarray,
) -> QuantizedStudentModel:
    """Apply symmetric per-tensor INT8 post-training quantization to StudentNet."""
    q_layers: list[QuantizedLinearLayer] = []
    for mod in student.modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            max_abs = float(np.max(np.abs(w)))
            scale = max(max_abs / 127.0, 1e-8)
            w_q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            q_layers.append(QuantizedLinearLayer(weight_q=w_q, bias_f32=b, scale=scale))
    return QuantizedStudentModel(
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        layers=q_layers,
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
