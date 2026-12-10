"""오디오 파일을 16kHz mono float32 배열로 읽는다.

라이선스를 위해 허용형(BSD) 라이브러리만 쓴다:
WAV 읽기는 scipy.io.wavfile, 리샘플링은 torchaudio.functional.resample.
(LGPL인 libsndfile/soxr, GPL일 수 있는 ffmpeg에 의존하지 않는다)

WAV가 아닌 파일(m4a·mp3·aac·flac·aiff·caf 등)은 컴퓨터에 이미 있는 변환 도구로 16kHz mono WAV로 바꿔 읽는다.
  1. afconvert: macOS에 기본으로 들어 있다.
  2. ffmpeg: 사용자가 따로 설치한 경우(주로 Linux 서버). 번들에 넣지 않고 설치된 프로그램을 부르기만 한다.
     파일 안의 주소(재생 목록 등)를 따라 네트워크에 접속하지 못하도록 로컬 파일만 열게 한다(-protocol_whitelist).
둘 다 별도 프로세스로 실행하며 번들에 포함·배포하지 않는다. 둘 다 없으면 WAV만 받는다.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16_000
BLOCK_SECONDS = 600  # 긴 녹음은 이만큼씩 바꿔 메모리를 아낀다 (3시간 44.1kHz 스테레오 WAV: 한꺼번에 13.2GB)


class UnsupportedAudioError(ValueError):
    pass


def _is_wav(head: bytes) -> bool:
    return head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE"


@dataclass(frozen=True)
class Converter:
    name: str  # afconvert | ffmpeg
    path: str

    def command(self, src: Path, out: Path) -> list[str]:
        """src를 16kHz mono 16비트 WAV(out)로 바꾸는 명령."""
        if self.name == "afconvert":
            return [self.path, "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(src), str(out)]
        return [
            self.path, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-protocol_whitelist", "file",  # 로컬 파일만 연다 (재생 목록 속 URL 등으로 접속하지 않게)
            "-i", str(src),
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(out),
        ]


def find_converter() -> Converter | None:
    """afconvert(macOS) → ffmpeg 순서로 찾는다. 둘 다 없으면 None."""
    afconvert = shutil.which("afconvert") or ("/usr/bin/afconvert" if Path("/usr/bin/afconvert").is_file() else None)
    if afconvert:
        return Converter("afconvert", afconvert)
    ffmpeg = shutil.which("ffmpeg")
    return Converter("ffmpeg", ffmpeg) if ffmpeg else None


def _convert_to_wav(path: Path, converter: Converter | None = None) -> np.ndarray:
    """afconvert나 ffmpeg로 16kHz mono 16비트 WAV로 바꿔 읽는다."""
    converter = converter or find_converter()
    if converter is None:
        raise UnsupportedAudioError(
            "WAV 파일만 지원합니다 (이 컴퓨터에는 다른 형식을 바꿀 afconvert나 ffmpeg가 없습니다)"
        )
    with tempfile.TemporaryDirectory(prefix="wav2txt-") as tmp:
        out = Path(tmp) / "converted.wav"
        proc = subprocess.run(converter.command(path, out), capture_output=True, text=True)
        if proc.returncode != 0 or not out.is_file():
            detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["알 수 없는 오류"]
            raise UnsupportedAudioError(f"읽을 수 없는 오디오 파일입니다 ({detail[0]})")
        return _read_wav(out)


def _read_wav(source) -> np.ndarray:
    from scipy.io import wavfile

    def read(mmap: bool):
        with warnings.catch_warnings():
            # afconvert 등이 넣는 부가 청크(FLLR, LIST…)는 건너뛰어도 되므로 경고를 숨긴다
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            return wavfile.read(source, mmap=mmap)

    try:
        # 파일 경로면 디스크에 둔 채(mmap) 조금씩 읽는다. 24비트처럼 mmap이 안 되는 형식은 한꺼번에 읽는다
        try:
            sr, data = read(mmap=isinstance(source, (str, Path)))
        except ValueError:
            if not isinstance(source, (str, Path)):
                raise
            sr, data = read(mmap=False)
    except ValueError as err:
        raise UnsupportedAudioError(f"WAV 파일을 읽을 수 없습니다 ({err})") from err

    if len(data) == 0:
        return np.zeros(0, dtype=np.float32)
    if sr == SAMPLE_RATE:
        return _mono_float32(data, 0, len(data))
    return _resample(data, sr)


def _mono_float32(data: np.ndarray, a: int, b: int) -> np.ndarray:
    """data[a:b]를 [-1, 1] float32 mono로 바꾼다(다채널은 평균). 큰 정수 배열을 통째로 float로 바꾸지 않게 나눠 바꾼다."""
    out = np.empty(b - a, dtype=np.float32)
    step = 1 << 22
    for i in range(a, b, step):
        part = _to_float32(np.asarray(data[i : min(i + step, b)]))
        out[i - a : i - a + len(part)] = part.mean(axis=1) if part.ndim == 2 else part
    return out


def _resample(data: np.ndarray, rate: int, block_seconds: float = BLOCK_SECONDS) -> np.ndarray:
    """rate의 WAV 샘플(정수·다채널 그대로) → 16kHz float32 mono.

    긴 소리는 앞뒤 1초씩 겹쳐 블록별로 mono·16kHz로 바꾸고 겹친 부분을 버린다(한꺼번에 바꾼 것과 같은 값).
    블록 경계를 rate/gcd 샘플의 배수에 맞춰 출력 샘플 위치가 정확히 맞물리게 한다.
    원래 샘플 속도의 float 사본을 녹음 전체만큼 만들지 않는다(3시간 44.1kHz면 1.9GB).
    """
    import torch
    import torchaudio.functional as F

    n = len(data)
    g = math.gcd(rate, SAMPLE_RATE)
    step_in, step_out = rate // g, SAMPLE_RATE // g
    block = max(1, int(block_seconds * rate) // step_in) * step_in
    pad = max(1, rate // step_in) * step_in  # 약 1초 (거르개 폭은 수십 샘플)
    if n <= block + 2 * pad:
        return F.resample(torch.from_numpy(_mono_float32(data, 0, n)), rate, SAMPLE_RATE).numpy()

    total = math.ceil(n * SAMPLE_RATE / rate)
    out = np.empty(total, dtype=np.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        a, b = max(0, start - pad), min(n, end + pad)
        y = F.resample(torch.from_numpy(_mono_float32(data, a, b)), rate, SAMPLE_RATE).numpy()
        first = start // step_in * step_out
        last = total if end == n else end // step_in * step_out
        skip = (start - a) // step_in * step_out
        out[first:last] = y[skip : skip + last - first]
    return out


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

    WAV는 바로 읽고, 다른 형식은 afconvert나 ffmpeg로 바꿔 읽는다. 파일 객체일 때 filename은 확장자 힌트로만 쓴다.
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
