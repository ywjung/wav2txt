"""오디오 파일을 16kHz mono float32 배열로 읽는다.

라이선스를 위해 허용형(BSD) 라이브러리만 쓴다:
WAV 읽기는 scipy.io.wavfile, 리샘플링은 torchaudio.functional.resample.
(LGPL인 libsndfile/soxr, GPL일 수 있는 ffmpeg에 의존하지 않는다)
전화 녹음 장비가 흔히 쓰는 G.711(μ-law·A-law) WAV는 scipy가 못 읽어 직접 푼다.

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
import struct
import subprocess
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16_000
WAV_ALAW, WAV_MULAW, WAV_EXTENSIBLE = 6, 7, 0xFFFE  # WAV fmt 청크의 형식 번호

# 두 채널의 위상이 반대면(마이크 배선 오류 등) 평균할 때 소리가 지워져 받아쓴 내용이 하나도 없다.
# 평균의 에너지가 채널 에너지의 이 비율(약 -20dB)보다 작으면 큰 채널 하나만 쓴다
CANCELLED_RATIO = 0.01

# 아주 작게 녹음된 소리는 받아쓰기가 말을 많이 놓친다. 회의 녹음(ES2004a)을 50분의 1로 줄이면 단어 956 → 719개,
# 크기를 맞춘 뒤에는 952개. 보통 크기에서는 차이가 없어, 작은 녹음만 키운다 (claudedocs 32절).
# 크기는 샘플 절댓값의 99.9% 지점으로 잰다(딱 소리 같은 짧은 잡음에 흔들리지 않게). 시험 녹음·실제 통화는 0.16~1.0
QUIET_LEVEL = 0.05
TARGET_LEVEL = 0.3
MAX_GAIN = 100.0  # 40dB. 말이 없는 녹음의 잡음을 끝없이 키우지 않게
_LEVEL_SAMPLES = 1_000_000  # 크기를 잴 때 고르게 뽑는 샘플 수 (3시간 녹음도 바로 잰다)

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
        # 상대 경로면 ffmpeg가 'call-10:30.m4a'의 앞부분을 프로토콜로, 둘 다 '-call.m4a'를 옵션으로 읽는다
        src = src.absolute()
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


def _g711_table(mulaw: bool) -> np.ndarray:
    """G.711 한 바이트 → 16비트 PCM 값 256개."""
    code = np.arange(256, dtype=np.int32)
    code = ~code & 0xFF if mulaw else code ^ 0x55
    exponent, mantissa = (code >> 4) & 7, code & 0x0F
    if mulaw:
        size = (((mantissa << 3) + 0x84) << exponent) - 0x84
        return np.where(code & 0x80, -size, size).astype(np.int16)
    size = np.where(exponent == 0, (mantissa << 4) + 8, ((mantissa << 4) + 0x108) << np.maximum(exponent - 1, 0))
    return np.where(code & 0x80, size, -size).astype(np.int16)


def _read_g711(source) -> tuple[int, np.ndarray] | None:
    """μ-law·A-law WAV면 (샘플 속도, int16 배열)을, 다른 형식이면 None을 돌려준다."""
    f = open(source, "rb") if isinstance(source, (str, Path)) else source
    try:
        f.seek(12)  # RIFF 머리말 다음부터 청크가 이어진다
        fmt = None
        while len(head := f.read(8)) == 8:
            name, size = head[:4], struct.unpack("<I", head[4:])[0]
            if name == b"fmt ":
                body = f.read(size + (size & 1))
                if len(body) < 16:
                    return None
                tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                if tag == WAV_EXTENSIBLE and len(body) >= 26:
                    tag = struct.unpack("<H", body[24:26])[0]
                if tag not in (WAV_ALAW, WAV_MULAW) or bits != 8 or not channels or not rate:
                    return None
                fmt = tag, channels, rate
            elif name == b"data":
                if fmt is None:
                    return None
                tag, channels, rate = fmt
                raw = np.frombuffer(f.read(size), dtype=np.uint8)  # 끝이 잘린 파일이면 있는 만큼 읽는다
                data = _g711_table(tag == WAV_MULAW)[raw[: len(raw) // channels * channels]]
                return rate, data.reshape(-1, channels) if channels > 1 else data
            else:
                f.seek(size + (size & 1), io.SEEK_CUR)
        return None
    finally:
        if f is not source:
            f.close()


def _finish_header(source):
    """녹음 프로그램이 도중에 꺼져 헤더의 크기가 0으로 남은 WAV면 크기를 채운 사본을, 그 밖에는 source를 그대로 돌려준다.

    그대로 읽으면 소리가 다 들어 있어도 빈 녹음이 되거나(data 크기 0) 깨진 파일이라는 오류가 난다(RIFF 크기 0).
    """
    f = open(source, "rb") if isinstance(source, (str, Path)) else source
    try:
        total = f.seek(0, io.SEEK_END)
        f.seek(0)
        if f.read(4) != b"RIFF":  # RF64는 크기를 다른 곳에 적는다
            return source
        riff = struct.unpack("<I", f.read(4))[0]
        f.seek(12)
        block = 1
        while len(head := f.read(8)) == 8:
            name, size = head[:4], struct.unpack("<I", head[4:])[0]
            at = f.tell()
            if name == b"data":
                break
            if name == b"fmt " and size >= 16:
                block = struct.unpack("<H", f.read(16)[12:14])[0] or 1
            f.seek(at + size + (size & 1))
        else:
            return source
        if size == 0 and at < total and not _only_chunks(f, total):
            size = min(total - at, 0xFFFFFFFF) // block * block
        elif size == 0 or riff + 8 >= at:
            return source
        f.seek(0)
        data = bytearray(f.read())
        data[4:8] = struct.pack("<I", min(total - 8, 0xFFFFFFFF))
        data[at - 4 : at] = struct.pack("<I", size)
        return io.BytesIO(data)
    finally:
        if f is source:
            f.seek(0)
        else:
            f.close()


def _only_chunks(f: BinaryIO, total: int) -> bool:
    """지금 위치부터 파일 끝까지가 부가 정보 청크(LIST 등)로만 되어 있는지."""
    while len(head := f.read(8)) == 8 and head[:4].isascii() and head[:4].decode().isprintable():
        size = struct.unpack("<I", head[4:])[0]
        if f.seek(size + (size & 1), io.SEEK_CUR) >= total:
            return f.tell() - total <= 1  # 마지막 청크의 채움 바이트는 없을 수 있다
    return False


def _read_wav(source) -> np.ndarray:
    from scipy.io import wavfile

    source = _finish_header(source)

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
    except (OSError, MemoryError):
        raise
    except Exception as err:  # scipy는 깨진 파일에서 UnboundLocalError·struct.error 등 여러 오류를 낸다
        if (g711 := _read_g711(source)) is None:
            detail = str(err) if isinstance(err, ValueError) else "파일이 깨졌거나 소리 데이터가 없습니다"
            raise UnsupportedAudioError(f"WAV 파일을 읽을 수 없습니다 ({detail})") from err
        sr, data = g711

    if len(data) == 0:
        return np.zeros(0, dtype=np.float32)
    data = _drop_cancelled_channel(data)
    if sr == SAMPLE_RATE:
        return _mono_float32(data, 0, len(data))
    return _resample(data, sr)


def _drop_cancelled_channel(data: np.ndarray) -> np.ndarray:
    """두 채널을 평균하면 서로 지워지는 녹음이면 소리가 큰 채널만 돌려준다. 그 밖에는 그대로."""
    if data.ndim != 2 or data.shape[1] != 2:
        return data
    part = _to_float32(np.asarray(data[:: max(1, len(data) // _LEVEL_SAMPLES)]))
    energy = np.mean(part * part, axis=0)
    if np.mean(part.mean(axis=1) ** 2) >= CANCELLED_RATIO * energy.mean():
        return data
    return data[:, int(np.argmax(energy))]


def boost_quiet(audio: np.ndarray) -> np.ndarray:
    """아주 작게 녹음된 소리를 보통 크기로 키운다. 충분히 크거나 아무 소리도 없으면 그대로 돌려준다."""
    if len(audio) == 0:
        return audio
    level = float(np.percentile(np.abs(audio[:: max(1, len(audio) // _LEVEL_SAMPLES)]), 99.9))
    if level <= 0 or level >= QUIET_LEVEL:
        return audio
    return np.clip(audio * np.float32(min(TARGET_LEVEL / level, MAX_GAIN)), -1.0, 1.0)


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
        # NaN이 하나라도 있으면 크기 맞추기(boost_quiet)와 모델이 녹음 전체를 NaN으로 만든다
        return np.nan_to_num(data.astype(np.float32), copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    raise UnsupportedAudioError(f"지원하지 않는 WAV 샘플 형식입니다: {data.dtype}")


def load_audio(source: str | Path | BinaryIO, filename: str | None = None) -> np.ndarray:
    """오디오(경로 또는 파일 객체)를 16kHz mono float32 1차원 배열로 돌려준다. 다채널은 평균해 mono로 만든다.

    WAV는 바로 읽고, 다른 형식과 바로 못 읽는 WAV(ADPCM 등으로 압축)는 afconvert나 ffmpeg로 바꿔 읽는다.
    파일 객체일 때 filename은 확장자 힌트로만 쓴다.
    """
    if hasattr(source, "read"):
        data = source.read()
        suffix = Path(filename).suffix if filename else ""
        with tempfile.TemporaryDirectory(prefix="wav2txt-") as tmp:
            path = Path(tmp) / f"input{suffix}"
            if not _is_wav(data[:12]):
                path.write_bytes(data)
                return _convert_to_wav(path)
            return _wav_or_convert(io.BytesIO(data), lambda: _write(path, data))

    path = Path(source)
    with open(path, "rb") as f:
        head = f.read(12)
    if not head:
        raise UnsupportedAudioError("빈 파일입니다 (0바이트)")
    return _wav_or_convert(str(path), lambda: path) if _is_wav(head) else _convert_to_wav(path)


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _wav_or_convert(source, as_path: Callable[[], Path]) -> np.ndarray:
    """WAV를 바로 읽고, 못 읽으면 변환 도구로 한 번 더 해 본다. 둘 다 안 되면 처음 오류를 알린다."""
    try:
        return _read_wav(source)
    except UnsupportedAudioError as err:
        converter = find_converter()
        if converter is None:
            raise
        try:
            return _convert_to_wav(as_path(), converter)
        except UnsupportedAudioError:
            raise err from None


def duration_seconds(audio: np.ndarray) -> float:
    return len(audio) / SAMPLE_RATE
