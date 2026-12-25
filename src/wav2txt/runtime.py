"""실행 환경 자동 인식: 이 컴퓨터의 OS·GPU·GPU 메모리·지원 정밀도를 알아내 장치와 정밀도를 고른다.

- NVIDIA GPU(CUDA) → Apple silicon(MPS) → CPU 순서로 고른다.
- GPU가 여러 개면 남은 메모리가 가장 많은 GPU를 고른다. CUDA_VISIBLE_DEVICES를 지정했으면 그 첫 GPU를 쓴다.
- bf16(모델 원래 정밀도)은 bf16 연산을 지원하는 GPU(CUDA compute capability 8.0 이상, Apple silicon)에서만 쓰고,
  그 밖에는 fp32를 쓴다 (fp16은 값이 넘칠 수 있어 쓰지 않는다).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

import torch

GIB = 1024**3
BF16_MIN_CAPABILITY = (8, 0)  # Ampere 이상. Turing(T4)·Volta(V100)는 bf16 연산이 없다


@dataclass(frozen=True)
class GpuStatus:
    """nvidia-smi가 알려 주는 GPU 상태. index는 PCI 버스 순서 (CUDA_DEVICE_ORDER=PCI_BUS_ID일 때 torch 번호와 같다)."""

    index: int
    free_mib: int
    driver: str


@dataclass(frozen=True)
class RuntimeInfo:
    os: str  # sys.platform: darwin, linux …
    machine: str  # arm64, x86_64, aarch64 …
    device: str  # cuda:0, mps, cpu
    dtype: str  # bfloat16, float32
    requested: str = "auto"
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    gpu_free_gb: float | None = None
    compute_capability: str | None = None
    gpu_count: int = 0
    cuda_version: str | None = None  # torch가 빌드된 CUDA 버전
    driver_version: str | None = None

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    def summary(self) -> str:
        precision = "bf16" if self.dtype == "bfloat16" else "fp32"
        if self.device.startswith("cuda"):
            index = self.device.partition(":")[2] or "0"
            memory = f", {self.gpu_memory_gb:.0f}GB" if self.gpu_memory_gb else ""
            return f"CUDA {index} ({self.gpu_name}{memory}, {precision})"
        if self.device == "mps":
            return f"Apple GPU (MPS, {precision})"
        return f"CPU ({precision}, GPU보다 훨씬 느림)"

    def as_dict(self) -> dict:
        return {**asdict(self), "summary": self.summary()}


def query_nvidia_smi(run=subprocess.run) -> list[GpuStatus]:
    """nvidia-smi로 GPU별 남은 메모리와 드라이버 버전을 읽는다. 없거나 실패하면 빈 목록."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        proc = run(
            [exe, "--query-gpu=index,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            gpus.append(GpuStatus(int(parts[0]), int(parts[1]), parts[2]))
    return gpus


def choose_cuda_index(count: int, gpus: list[GpuStatus]) -> int:
    """남은 메모리가 가장 많은 GPU 번호. GPU가 하나이거나 nvidia-smi 정보가 torch와 맞지 않으면 0."""
    if count <= 1 or len(gpus) != count:
        return 0
    return max(gpus, key=lambda g: (g.free_mib, -g.index)).index


def detect_runtime(requested: str = "auto", nvidia_smi=query_nvidia_smi) -> RuntimeInfo:
    """requested: auto | cuda | mps | cpu. 지정한 장치를 쓸 수 없으면 이유를 담아 RuntimeError를 낸다."""
    # nvidia-smi 번호와 torch 번호를 맞춘다 (CUDA를 처음 쓰기 전에만 효과가 있다)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    base = {"os": sys.platform, "machine": platform.machine(), "requested": requested}

    want = requested
    if want == "auto":
        if torch.cuda.is_available():
            want = "cuda"
        elif torch.backends.mps.is_available():
            want = "mps"
        else:
            want = "cpu"

    if want == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU를 쓸 수 없습니다. NVIDIA 드라이버가 설치되어 있는지(nvidia-smi), "
                "CUDA용 torch가 설치되어 있는지 확인하세요."
            )
        count = torch.cuda.device_count()
        gpus = nvidia_smi()
        # nvidia-smi 번호가 torch 번호와 같을 때만 GPU별 정보를 쓴다:
        # CUDA_VISIBLE_DEVICES로 사용자가 직접 골랐거나 다른 번호 순서를 지정했으면 그 첫 GPU를 그대로 쓴다
        same_order = os.environ.get("CUDA_VISIBLE_DEVICES") is None and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
        index = choose_cuda_index(count, gpus if same_order else [])
        props = torch.cuda.get_device_properties(index)
        capability = (props.major, props.minor)
        status = next((g for g in gpus if g.index == index), None) if same_order else None
        return RuntimeInfo(
            **base,
            device=f"cuda:{index}",
            dtype="bfloat16" if capability >= BF16_MIN_CAPABILITY else "float32",
            gpu_name=props.name,
            gpu_memory_gb=round(props.total_memory / GIB, 1),
            gpu_free_gb=round(status.free_mib / 1024, 1) if status else None,
            compute_capability=f"{props.major}.{props.minor}",
            gpu_count=count,
            cuda_version=torch.version.cuda,
            driver_version=gpus[0].driver if gpus else None,
        )
    if want == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple GPU(MPS)를 쓸 수 없습니다. Apple silicon Mac에서만 쓸 수 있습니다.")
        return RuntimeInfo(**base, device="mps", dtype="bfloat16", gpu_name="Apple GPU", gpu_count=1)
    if want == "cpu":
        return RuntimeInfo(**base, device="cpu", dtype="float32")
    raise RuntimeError(f"알 수 없는 장치입니다: {requested} (auto, cuda, mps, cpu 중 하나)")


def release_cache(device: torch.device) -> None:
    """GPU가 잡아 둔 여유 메모리를 돌려준다 (다음 구간·화자 분리가 쓸 수 있게)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def is_out_of_memory(err: BaseException) -> bool:
    """CUDA는 torch.OutOfMemoryError, MPS는 'MPS backend out of memory' RuntimeError를 낸다. pyannote는 이를 MemoryError로 바꿔 올린다."""
    return isinstance(err, (torch.OutOfMemoryError, MemoryError)) or (
        isinstance(err, RuntimeError) and "out of memory" in str(err).lower()
    )
