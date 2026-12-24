"""Wav2TxtPipeline.run의 흐름을 실제 모델 없이 확인한다."""

import numpy as np
import pytest

from wav2txt.audio import SAMPLE_RATE
from wav2txt.diarize import Diarization
from wav2txt.models import Turn, Word
from wav2txt.offline import ModelPaths
from wav2txt.pipeline import Options, Wav2TxtPipeline

# A가 0~300초, 300~302초에 B로 잘못 묶인 짧은 조각, 다시 A
TURNS = [Turn(0.0, 300.0, "A"), Turn(300.0, 302.0, "B"), Turn(302.0, 400.0, "A")]
WORDS = [Word("하나", 100.0, 100.5), Word("둘", 300.5, 301.5), Word("셋", 350.0, 350.5)]


class FakeTranscriber:
    def transcribe(self, audio, language=None, transcript_mode=None, progress=None):
        return "", list(WORDS)


class FakeDiarizer:
    def diarize(self, audio, **kwargs):
        return Diarization(list(TURNS), {"A": np.array([1.0, 0.0]), "B": np.array([0.6, 0.8])})

    def embedder(self, audio):
        return lambda spans: [None] * len(spans)


def run(options: Options):
    pipeline = Wav2TxtPipeline(ModelPaths.__new__(ModelPaths))
    pipeline._transcriber, pipeline._diarizer = FakeTranscriber(), FakeDiarizer()
    return pipeline.run(np.zeros(400 * SAMPLE_RATE, dtype=np.float32), options)


def test_auto_speaker_count_merges_tiny_speaker():
    result = run(Options())
    assert result.speakers == ["화자1"]
    assert {t.speaker for t in result.turns} == {"화자1"}


def test_given_speaker_count_is_respected():
    assert len(run(Options(num_speakers=2)).speakers) == 2
    assert len(run(Options(min_speakers=2)).speakers) == 2


@pytest.mark.parametrize(
    "kwargs",
    [{"num_speakers": 0}, {"num_speakers": -1}, {"min_speakers": 0}, {"max_speakers": 2.5}, {"num_speakers": True},
     {"min_speakers": 3, "max_speakers": 2}],
)
def test_invalid_speaker_counts_are_rejected_up_front(kwargs):
    with pytest.raises(ValueError):
        Options(**kwargs)


def test_valid_speaker_counts_are_accepted():
    Options(num_speakers=1)
    Options(min_speakers=2, max_speakers=2)
    Options(min_speakers=2)


def test_cli_rejects_bad_counts_before_loading_models(tmp_path, monkeypatch, capsys):
    from wav2txt import cli

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(cli, "find_models", lambda *a: pytest.fail("모델을 찾기 전에 멈춰야 합니다"))
    monkeypatch.setattr(cli, "block_network", lambda: None)  # 진짜로 막으면 이 프로세스의 뒤 테스트(로컬 서버)가 모두 막힌다
    assert cli.main([str(wav), "--min-speakers", "3", "--max-speakers", "2"]) == 2
    assert cli.main([str(wav), "--num-speakers", "0"]) == 2
    err = capsys.readouterr().err
    assert "최소 화자 수(3)가 최대 화자 수(2)보다 큽니다" in err and "1 이상의 정수" in err


def test_unknown_language_is_rejected_up_front():
    with pytest.raises(ValueError, match="지원하지 않는 언어"):
        Options(language="xx")
    Options(language="en")
    Options(language=None)  # 자동 감지


def test_quiet_recording_is_boosted_before_both_models():
    heard = []

    class Transcriber(FakeTranscriber):
        def transcribe(self, audio, **kwargs):
            heard.append(float(np.abs(audio).max()))
            return "", list(WORDS)

    class Diarizer(FakeDiarizer):
        def diarize(self, audio, **kwargs):
            heard.append(float(np.abs(audio).max()))
            return super().diarize(audio, **kwargs)

    pipeline = Wav2TxtPipeline(ModelPaths.__new__(ModelPaths))
    pipeline._transcriber, pipeline._diarizer = Transcriber(), Diarizer()
    audio = np.tile(np.array([0.01, -0.01], dtype=np.float32), 200 * SAMPLE_RATE)
    pipeline.run(audio, Options())
    assert heard == pytest.approx([0.3, 0.3], rel=0.01)


def test_long_pause_by_one_speaker_starts_a_new_line():
    result = run(Options())  # 단어 사이가 200초·48초씩 떨어져 있다
    assert [u.text for u in result.utterances] == ["하나", "둘", "셋"]
    assert {u.speaker for u in result.utterances} == {"화자1"}
