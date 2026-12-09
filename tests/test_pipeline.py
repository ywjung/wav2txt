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
