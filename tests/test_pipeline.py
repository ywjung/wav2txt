"""Wav2TxtPipeline.run의 흐름을 실제 모델 없이 확인한다."""

import numpy as np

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
