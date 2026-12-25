import io

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.audio import SAMPLE_RATE, Converter, UnsupportedAudioError, boost_quiet, load_audio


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


# ---------------------------------------------------------------- 전화 녹음 형식·이상한 파일


def g711_wav(tag: int, payload: bytes, channels: int = 1, rate: int = 8000, extra: bytes = b"") -> bytes:
    import struct

    fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * channels, channels, 8) + struct.pack("<H", 0)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra + b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_g711_tables_match_the_standard():
    from wav2txt.audio import _g711_table

    mulaw, alaw = _g711_table(True), _g711_table(False)
    assert [mulaw[c] for c in (0x00, 0x80, 0xFF, 0x7F)] == [-32124, 32124, 0, 0]
    assert [alaw[c] for c in (0xD5, 0x55, 0xAA, 0x2A)] == [8, -8, 32256, -32256]


@pytest.mark.parametrize("tag, loud", [(7, 0x80), (6, 0xAA)])  # μ-law, A-law의 가장 큰 양수
def test_telephone_wav_is_read_without_a_converter(tmp_path, monkeypatch, tag, loud):
    from wav2txt import audio

    monkeypatch.setattr(audio, "find_converter", lambda: None)
    path = tmp_path / "call.wav"
    path.write_bytes(g711_wav(tag, bytes([loud]) * 8000, extra=b"LIST\x04\x00\x00\x00abcd"))
    for source in (path, io.BytesIO(path.read_bytes())):
        x = load_audio(source)
        assert len(x) == SAMPLE_RATE and x[4000:12000].min() > 0.9
    stereo = g711_wav(tag, bytes([loud]) * 8001, channels=2)  # 끝이 잘려 채널 수로 나누어떨어지지 않아도 읽는다
    assert len(load_audio(io.BytesIO(stereo))) == SAMPLE_RATE // 2


def test_broken_and_empty_files_report_clear_errors(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(UnsupportedAudioError, match="빈 파일"):
        load_audio(empty)
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF\x24\x00\x00\x00WAVE" + b"\0" * 20)
    with pytest.raises(UnsupportedAudioError, match="WAV 파일을 읽을 수 없습니다"):
        load_audio(broken)


def unfinished_wav(payload: bytes, data_size: int, riff_size: int | None, tag: int = 1, bits: int = 16, channels: int = 1) -> bytes:
    """녹음 프로그램이 도중에 꺼져 헤더의 크기를 채우지 못한 8kHz WAV. riff_size가 None이면 맞는 값."""
    import struct

    block = channels * bits // 8
    fmt = struct.pack("<HHIIHH", tag, channels, 8000, 8000 * block, block, bits)
    body = b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", data_size) + payload
    return b"RIFF" + struct.pack("<I", len(body) if riff_size is None else riff_size) + body


@pytest.mark.parametrize("data_size, riff_size", [(0, 0), (0, 36), (0, None), (48000, 0)])
def test_recording_with_unfinished_header_is_read(data_size, riff_size, tmp_path, monkeypatch):
    from wav2txt import audio

    monkeypatch.setattr(audio, "find_converter", lambda: None)
    payload = (0.3 * 32767 * np.sin(np.arange(24000) / 5)).astype("<i2").tobytes()
    path = tmp_path / "a.wav"
    path.write_bytes(unfinished_wav(payload, data_size, riff_size))
    for source in (path, io.BytesIO(path.read_bytes())):
        x = load_audio(source)
        assert len(x) == 3 * SAMPLE_RATE and 0.25 < np.abs(x[100:-100]).max() < 0.35


def test_unfinished_header_is_read_in_other_formats(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(unfinished_wav(bytes([0x80]) * 8000, 0, 0, tag=7, bits=8))  # μ-law
    assert len(load_audio(path)) == SAMPLE_RATE
    path.write_bytes(unfinished_wav(b"\x00\x10" * 16001, 0, 0, channels=2))  # 마지막 샘플이 한 채널만 적힌 채 꺼졌다
    assert len(load_audio(path)) == SAMPLE_RATE


def test_wav_without_sound_stays_empty(tmp_path):
    path = tmp_path / "a.wav"
    for extra in (b"", b"LIST\x04\x00\x00\x00INFO"):  # 소리 뒤에 붙는 부가 정보를 소리로 읽지 않는다
        path.write_bytes(unfinished_wav(extra, 0, None))
        assert len(load_audio(path)) == 0


def test_opposite_phase_stereo_keeps_the_sound():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    left = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert np.abs(load_audio(wav(np.stack([left, -left], axis=1), SAMPLE_RATE))).max() > 0.45
    one_side = np.stack([left, np.zeros_like(left)], axis=1)  # 한쪽에만 소리가 있는 통화 녹음은 그대로 평균한다
    assert np.abs(load_audio(wav(one_side, SAMPLE_RATE))).max() == pytest.approx(0.25, abs=0.01)


def test_only_very_quiet_audio_is_boosted():
    from wav2txt.audio import boost_quiet

    wave = np.sin(np.linspace(0, 2000, 160000)).astype(np.float32)
    normal = 0.2 * wave
    assert boost_quiet(normal) is normal
    assert np.abs(boost_quiet(0.01 * wave)).max() == pytest.approx(0.3, rel=0.02)
    assert np.abs(boost_quiet(0.0001 * wave)).max() == pytest.approx(0.01, rel=0.02)  # 최대 100배
    silent = np.zeros(1600, dtype=np.float32)
    assert boost_quiet(silent) is silent
    click = 0.01 * wave
    click[500] = 1.0  # 딱 소리 하나 때문에 큰 녹음으로 보지 않는다
    assert np.median(np.abs(boost_quiet(click))) > 0.1 and np.abs(boost_quiet(click)).max() <= 1.0


def test_broken_float_samples_do_not_erase_the_recording(tmp_path):
    samples = (0.02 * np.sin(np.arange(16000) / 10)).astype(np.float32)  # 작은 소리라 boost_quiet도 거친다
    samples[[5, 6, 7]] = np.nan, np.inf, -np.inf
    wavfile.write(tmp_path / "a.wav", 16000, samples)
    audio = boost_quiet(load_audio(tmp_path / "a.wav"))
    assert np.all(np.isfinite(audio)) and np.abs(audio[8:]).max() > 0.2


@pytest.mark.parametrize("name", ["call-10:30.m4a", "-call.m4a"])
def test_converters_get_a_path_they_cannot_misread(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for tool in ("ffmpeg", "afconvert"):  # ffmpeg는 'call-10:'을 프로토콜로, 둘 다 '-call'을 옵션으로 읽는다
        command = Converter(tool, tool).command(Path(name), tmp_path / "out.wav")
        assert str(tmp_path / name) in command and name not in command
