"""WAV 파일을 16kHz mono float32 배열로 읽는다.

라이선스를 위해 허용형(BSD) 라이브러리만 쓴다:
WAV 읽기는 scipy.io.wavfile, 리샘플링은 torchaudio.functional.resample.
(LGPL인 libsndfile/soxr, GPL일 수 있는 ffmpeg에 의존하지 않는다)
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16_000


class UnsupportedAudioError(ValueError):
    pass


def _to_float32(data: np.ndarray) -> np.ndarray:
    """정수 PCM은 [-1, 1] 범위로 정규화한다. 24비트는 scipy가 int32 상위 바이트에 담아 준다."""
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype == np.int32:
        return (data.astype(np.float64) / 2147483648.0).astype(np.float32)
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32)
    raise UnsupportedAudioError(f"지원하지 않는 WAV 샘플 형식입니다: {data.dtype}")


def load_audio(source: str | Path | BinaryIO) -> np.ndarray:
    """WAV(경로 또는 파일 객체)를 16kHz mono float32 1차원 배열로 돌려준다. 다채널은 평균해 mono로 만든다."""
    from scipy.io import wavfile

    try:
        sr, data = wavfile.read(source if hasattr(source, "read") else str(source))
    except ValueError as err:
        raise UnsupportedAudioError(f"WAV 파일만 지원합니다 ({err})") from err

    audio = _to_float32(np.asarray(data))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE and len(audio):
        import torch
        import torchaudio.functional as F

        audio = F.resample(torch.from_numpy(np.ascontiguousarray(audio)), sr, SAMPLE_RATE).numpy()
    return np.ascontiguousarray(audio, dtype=np.float32)


def duration_seconds(audio: np.ndarray) -> float:
    return len(audio) / SAMPLE_RATE
