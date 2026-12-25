"""실행 환경 자동 인식: GPU 없이 torch·nvidia-smi를 흉내 내 장치·정밀도 선택을 확인한다."""

from types import SimpleNamespace

import pytest
import torch

import wav2txt.runtime as runtime
from wav2txt.runtime import GpuStatus, choose_cuda_index, detect_runtime, query_nvidia_smi


def fake_cuda(monkeypatch, gpus, available=True):
    """gpus: [(이름, 메모리GB, (major, minor))]"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(gpus))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name=gpus[i][0], total_memory=gpus[i][1] * 1024**3, major=gpus[i][2][0], minor=gpus[i][2][1]),
    )
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def smi(*free_mib, driver="580.95.05"):
    return lambda: [GpuStatus(i, f, driver) for i, f in enumerate(free_mib)]


def test_auto_picks_the_cuda_gpu_with_most_free_memory(monkeypatch):
    fake_cuda(monkeypatch, [("NVIDIA L40S", 48, (8, 9)), ("NVIDIA L40S", 48, (8, 9))])
    info = detect_runtime("auto", nvidia_smi=smi(1000, 40000))
    assert info.device == "cuda:1" and info.dtype == "bfloat16"
    assert info.gpu_free_gb == pytest.approx(39.1, abs=0.1) and info.driver_version == "580.95.05"
    assert info.summary() == "CUDA 1 (NVIDIA L40S, 48GB, bf16)"
    assert info.as_dict()["summary"] == info.summary()


def test_old_gpu_without_bf16_uses_fp32(monkeypatch):
    fake_cuda(monkeypatch, [("Tesla T4", 15, (7, 5))])
    info = detect_runtime("auto", nvidia_smi=smi(15000))
    assert info.device == "cuda:0" and info.dtype == "float32" and info.torch_dtype is torch.float32


def test_user_chosen_gpus_are_respected(monkeypatch):
    fake_cuda(monkeypatch, [("A", 24, (8, 6)), ("B", 24, (8, 6))])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")  # nvidia-smi 번호와 torch 번호가 달라진다
    info = detect_runtime("auto", nvidia_smi=smi(100, 20000))
    assert info.device == "cuda:0" and info.gpu_free_gb is None


def test_gpu_info_is_ignored_when_counts_do_not_match():
    assert choose_cuda_index(2, [GpuStatus(0, 10, "x")]) == 0
    assert choose_cuda_index(3, [GpuStatus(0, 10, "x"), GpuStatus(1, 50, "x"), GpuStatus(2, 50, "x")]) == 1


def test_falls_back_to_mps_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert detect_runtime().device == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    info = detect_runtime()
    assert info.device == "cpu" and info.dtype == "float32" and "CPU" in info.summary()


def test_requested_device_that_is_missing_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU를 쓸 수 없습니다"):
        detect_runtime("cuda")
    with pytest.raises(RuntimeError, match="MPS"):
        detect_runtime("mps")


def test_nvidia_smi_output_is_parsed(monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    out = "0, 40000, 580.95.05\n1, 512, 580.95.05\n"
    gpus = query_nvidia_smi(run=lambda *a, **k: SimpleNamespace(returncode=0, stdout=out))
    assert gpus == [GpuStatus(0, 40000, "580.95.05"), GpuStatus(1, 512, "580.95.05")]
    failed = query_nvidia_smi(run=lambda *a, **k: SimpleNamespace(returncode=9, stdout=""))
    assert failed == []
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    assert query_nvidia_smi() == []


def test_out_of_memory_errors_are_recognised():
    assert runtime.is_out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))
    assert runtime.is_out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)"))
    assert runtime.is_out_of_memory(MemoryError("batch_size ( 32) is probably too large."))  # pyannote가 바꿔 올리는 오류
    assert not runtime.is_out_of_memory(ValueError("out of range"))
