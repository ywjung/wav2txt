import io

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.audio import SAMPLE_RATE, UnsupportedAudioError, load_audio


def wav(data: np.ndarray, sr: int) -> io.BytesIO:
    buf = io.BytesIO()
    wavfile.write(buf, sr, data)
    buf.seek(0)
    return buf


def test_stereo_int16_44k_becomes_mono_16k_float():
    t = np.arange(44100) / 44100
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.stack([left, left], axis=1)
    audio = load_audio(wav(stereo, 44100))
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) - SAMPLE_RATE) <= 1
    assert 0.45 < np.abs(audio).max() < 0.55


def test_float32_16k_is_unchanged():
    data = np.linspace(-1, 1, 1600, dtype=np.float32)
    np.testing.assert_allclose(load_audio(wav(data, 16000)), data)


def test_int32_and_uint8_are_normalized():
    assert np.isclose(load_audio(wav(np.array([2**30], dtype=np.int32), 16000))[0], 0.5)
    assert np.isclose(load_audio(wav(np.array([192], dtype=np.uint8), 16000))[0], 0.5)


def test_path_input(tmp_path):
    path = tmp_path / "a.wav"
    wavfile.write(path, 16000, np.zeros(160, dtype=np.int16))
    assert len(load_audio(path)) == 160


def test_non_wav_is_rejected():
    with pytest.raises(UnsupportedAudioError):
        load_audio(io.BytesIO(b"OggS" + b"\0" * 100))


# ---------------------------------------------------------------- WAV가 아닌 형식 (macOS afconvert)

import subprocess  # noqa: E402

from wav2txt.audio import find_converter  # noqa: E402

needs_afconvert = pytest.mark.skipif(find_converter() is None, reason="afconvert는 macOS에만 있다")


def tone(seconds=1.0, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    return (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767).astype(np.int16)


@needs_afconvert
@pytest.mark.parametrize("fmt, data_format, suffix", [("m4af", "aac", ".m4a"), ("AIFF", "BEI16", ".aiff")])
def test_other_formats_are_converted(tmp_path, fmt, data_format, suffix):
    src = tmp_path / "src.wav"
    wavfile.write(src, 44100, np.stack([tone(), tone()], axis=1))  # 스테레오 44.1kHz
    out = tmp_path / f"voice{suffix}"
    subprocess.run(["afconvert", "-f", fmt, "-d", data_format, str(src), str(out)], check=True)

    audio = load_audio(out)  # 경로
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) / SAMPLE_RATE - 1.0) < 0.1
    assert 0.1 < np.abs(audio).max() <= 1.0

    from_upload = load_audio(io.BytesIO(out.read_bytes()), filename=f"회의{suffix}")  # 업로드(파일 객체)
    assert abs(len(from_upload) - len(audio)) < SAMPLE_RATE * 0.05


@needs_afconvert
def test_unreadable_file_reports_clear_error(tmp_path):
    bad = tmp_path / "broken.m4a"
    bad.write_bytes(b"not really audio" * 100)
    with pytest.raises(UnsupportedAudioError, match="읽을 수 없는 오디오"):
        load_audio(bad)


def test_without_converter_only_wav_is_accepted(monkeypatch):
    import wav2txt.audio as audio_mod

    monkeypatch.setattr(audio_mod, "find_converter", lambda: None)
    with pytest.raises(UnsupportedAudioError, match="WAV 파일만"):
        load_audio(io.BytesIO(b"ID3" + b"\0" * 100), filename="a.mp3")


@pytest.mark.parametrize("rate", [44100, 48000, 22050, 8000])
def test_long_resample_in_blocks_matches_one_pass(rate):
    import torch
    import torchaudio.functional as F

    from wav2txt.audio import _resample

    rng = np.random.default_rng(rate)
    stereo = (rng.normal(0, 0.2, (int(7.3 * rate), 2)) * 32767).astype(np.int16)
    whole = F.resample(torch.from_numpy(stereo.astype(np.float32).mean(axis=1) / 32768.0), rate, SAMPLE_RATE).numpy()
    blocks = _resample(stereo, rate, block_seconds=1.0)  # 1초 블록 + 앞뒤 1초 겹침으로 나눠 바꾼다
    assert len(blocks) == len(whole)
    np.testing.assert_allclose(blocks, whole, atol=1e-6)


def test_wav_path_is_read_without_loading_all_at_once(tmp_path):
    # 경로로 읽으면 디스크에 둔 채(mmap) 블록별로 바꾼다. 결과는 파일 객체로 읽은 것과 같다
    rng = np.random.default_rng(1)
    stereo = (rng.normal(0, 0.2, (3 * 48000, 2)) * 32767).astype(np.int16)
    path = tmp_path / "a.wav"
    wavfile.write(path, 48000, stereo)
    np.testing.assert_array_equal(load_audio(path), load_audio(wav(stereo, 48000)))


# ---------------------------------------------------------------- ffmpeg (주로 Linux 서버)

import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

from wav2txt.audio import Converter, _convert_to_wav  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg가 설치되어 있지 않다")


def test_afconvert_is_preferred_then_ffmpeg(monkeypatch):
    import wav2txt.audio as audio_mod

    paths = {"afconvert": "/usr/bin/afconvert", "ffmpeg": "/usr/bin/ffmpeg"}
    monkeypatch.setattr(audio_mod.Path, "is_file", lambda self: False)
    monkeypatch.setattr(audio_mod.shutil, "which", lambda name: paths.get(name))
    assert find_converter() == Converter("afconvert", "/usr/bin/afconvert")
    del paths["afconvert"]
    assert find_converter() == Converter("ffmpeg", "/usr/bin/ffmpeg")
    del paths["ffmpeg"]
    assert find_converter() is None


def test_ffmpeg_only_opens_local_files():
    cmd = Converter("ffmpeg", "ffmpeg").command(Path("a.m4a"), Path("b.wav"))
    assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
    assert cmd.index("-protocol_whitelist") < cmd.index("-i")  # 입력에 적용되는 옵션이다


@needs_ffmpeg
def test_ffmpeg_converts_other_formats(tmp_path):
    src = tmp_path / "src.wav"
    wavfile.write(src, 44100, np.stack([tone(), tone()], axis=1))
    out = tmp_path / "voice.flac"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src), str(out)], check=True)
    audio = _convert_to_wav(out, Converter("ffmpeg", shutil.which("ffmpeg")))
    assert audio.dtype == np.float32 and abs(len(audio) / SAMPLE_RATE - 1.0) < 0.1
    assert 0.1 < np.abs(audio).max() <= 1.0


@needs_ffmpeg
def test_ffmpeg_reports_unreadable_files(tmp_path):
    bad = tmp_path / "broken.mp3"
    bad.write_bytes(b"not really audio" * 100)
    with pytest.raises(UnsupportedAudioError, match="읽을 수 없는 오디오"):
        _convert_to_wav(bad, Converter("ffmpeg", shutil.which("ffmpeg")))
