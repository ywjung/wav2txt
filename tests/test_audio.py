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
