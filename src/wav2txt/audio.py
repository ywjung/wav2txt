"""오디오 파일을 16kHz mono float32 배열로 읽는다.

라이선스를 위해 허용형(BSD) 라이브러리만 쓴다:
WAV 읽기는 scipy.io.wavfile, 리샘플링은 torchaudio.functional.resample.
(LGPL인 libsndfile/soxr, GPL일 수 있는 ffmpeg에 의존하지 않는다)

WAV가 아닌 파일(m4a·mp3·aac·flac·aiff·caf 등)은 macOS에 기본으로 들어 있는 afconvert로 16kHz mono WAV로
바꿔 읽는다. 별도 프로세스로 실행하는 운영체제 도구라 번들에 포함·배포하지 않고, 네트워크도 쓰지 않는다.
afconvert가 없는 환경(macOS 외)에서는 WAV만 받는다.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16_000


class UnsupportedAudioError(ValueError):
    pass


def _is_wav(head: bytes) -> bool:
    return head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE"


def find_converter() -> str | None:
    return shutil.which("afconvert") or ("/usr/bin/afconvert" if Path("/usr/bin/afconvert").is_file() else None)


def _convert_to_wav(path: Path) -> np.ndarray:
    """afconvert로 16kHz mono 16비트 WAV로 바꿔 읽는다."""
    converter = find_converter()
    if converter is None:
        raise UnsupportedAudioError("WAV 파일만 지원합니다 (이 컴퓨터에는 다른 형식을 바꿀 afconvert가 없습니다)")
    with tempfile.TemporaryDirectory(prefix="wav2txt-") as tmp:
        out = Path(tmp) / "converted.wav"
        proc = subprocess.run(
            [converter, "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(path), str(out)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not out.is_file():
            detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["알 수 없는 오류"]
            raise UnsupportedAudioError(f"읽을 수 없는 오디오 파일입니다 ({detail[0]})")
        return _read_wav(out)


def _read_wav(source) -> np.ndarray:
    from scipy.io import wavfile

    try:
        with warnings.catch_warnings():
            # afconvert 등이 넣는 부가 청크(FLLR, LIST…)는 건너뛰어도 되므로 경고를 숨긴다
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            sr, data = wavfile.read(source)
    except ValueError as err:
        raise UnsupportedAudioError(f"WAV 파일을 읽을 수 없습니다 ({err})") from err

    audio = _to_float32(np.asarray(data))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE and len(audio):
        import torch
        import torchaudio.functional as F

        audio = F.resample(torch.from_numpy(np.ascontiguousarray(audio)), sr, SAMPLE_RATE).numpy()
    return np.ascontiguousarray(audio, dtype=np.float32)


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


def load_audio(source: str | Path | BinaryIO, filename: str | None = None) -> np.ndarray:
    """오디오(경로 또는 파일 객체)를 16kHz mono float32 1차원 배열로 돌려준다. 다채널은 평균해 mono로 만든다.

    WAV는 바로 읽고, 다른 형식은 afconvert로 바꿔 읽는다. 파일 객체일 때 filename은 확장자 힌트로만 쓴다.
    """
    if hasattr(source, "read"):
        data = source.read()
        if _is_wav(data[:12]):
            return _read_wav(io.BytesIO(data))
        suffix = Path(filename).suffix if filename else ""
        with tempfile.TemporaryDirectory(prefix="wav2txt-") as tmp:
            path = Path(tmp) / f"input{suffix}"
            path.write_bytes(data)
            return _convert_to_wav(path)

    path = Path(source)
    with open(path, "rb") as f:
        head = f.read(12)
    return _read_wav(str(path)) if _is_wav(head) else _convert_to_wav(path)


def duration_seconds(audio: np.ndarray) -> float:
    return len(audio) / SAMPLE_RATE
