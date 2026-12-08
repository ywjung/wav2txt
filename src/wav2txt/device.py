"""연산 장치 선택: cuda → mps(Apple silicon) → cpu."""

from __future__ import annotations

import torch


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_dtype(device: torch.device) -> torch.dtype:
    """GPU 계열은 bf16(모델 원래 정밀도), CPU는 안정성을 위해 fp32."""
    return torch.float32 if device.type == "cpu" else torch.bfloat16
