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
