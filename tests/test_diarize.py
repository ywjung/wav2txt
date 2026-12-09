"""Diarizer.embedder: 문장 구간을 고정 길이로 만들어 묶어 계산하는지 (실제 모델 없이 확인)."""

from types import SimpleNamespace

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.diarize import EMBED_WINDOW, Diarization, Diarizer, SkipSilentEmbedding, merge_small_speakers
from wav2txt.models import Turn


class FakeEmbedding:
    def __init__(self):
        self.shapes = []
        self.inputs = []

    def __call__(self, waveforms: torch.Tensor, masks=None) -> np.ndarray:
        self.shapes.append(tuple(waveforms.shape))
        self.inputs.append(waveforms.numpy().copy())
        # 특징 = [평균, 최댓값] → 어떤 소리가 들어갔는지 확인할 수 있게
        x = waveforms[:, 0, :].numpy()
        return np.stack([x.mean(axis=1), x.max(axis=1)], axis=1)


def make(model):
    diarizer = Diarizer.__new__(Diarizer)  # 모델 파일 없이 embedder만 시험
    diarizer.pipeline = SimpleNamespace(_embedding=model)
    return diarizer


def test_embedder_uses_fixed_length_batches_of_only_the_span_audio():
    audio = np.zeros(20 * SAMPLE_RATE, dtype=np.float32)
    audio[2 * SAMPLE_RATE : 4 * SAMPLE_RATE] = 0.5  # 2~4초: 화자 소리
    audio[4 * SAMPLE_RATE : 6 * SAMPLE_RATE] = 0.9  # 4~6초: 옆 화자 소리
    model = FakeEmbedding()
    embed = make(model).embedder(audio, batch_size=2)

    out = embed([(2.0, 4.0), (4.0, 6.0), (10.0, 10.2), (0.0, 20.0)])

    window = int(EMBED_WINDOW * SAMPLE_RATE)
    assert model.shapes == [(2, 1, window), (1, 1, window)]  # 길이가 고정이고 batch_size씩 묶임
    assert np.allclose(out[0], [0.5, 0.5])  # 옆 화자(0.9)가 섞이지 않고 구간 소리만 되풀이됨
    assert np.allclose(out[1], [0.9, 0.9])
    assert out[2] is None  # 0.5초보다 짧은 구간은 계산하지 않음
    assert out[3] is not None and model.inputs[1].shape[-1] == window  # 창보다 긴 구간은 가운데만


def test_embedder_without_model_returns_none():
    embed = make(None).embedder(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert embed([(0.0, 1.0)]) == [None]


# ---------------------------------------------------------------- 말이 아주 적은 화자 합치기

CENTROIDS = {
    "A": np.array([1.0, 0.0, 0.0]),
    "B": np.array([0.0, 1.0, 0.0]),
    "C": np.array([0.0, 0.0, 1.0]),
    "X": np.array([0.2, 1.0, 0.1]),  # B와 가장 가까움
}


def long_talk(extra_seconds: float) -> Diarization:
    """A·B·C가 100초씩 말하고, X가 extra_seconds초를 두 조각으로 말한 결과."""
    turns = [
        Turn(0.0, 100.0, "A"),
        Turn(100.0, 150.0, "B"),
        Turn(150.0, 150.0 + extra_seconds / 2, "X"),
        Turn(150.0 + extra_seconds / 2, 200.0 + extra_seconds / 2, "B"),
        Turn(200.0 + extra_seconds / 2, 300.0 + extra_seconds / 2, "C"),
        Turn(400.0, 400.0 + extra_seconds / 2, "X"),
    ]
    return Diarization(turns, dict(CENTROIDS))


def test_small_speaker_is_merged_into_closest_voice():
    out = merge_small_speakers(long_talk(4.0))  # X: 4초, 전체의 1.3%

    assert set(out.centroids) == {"A", "B", "C"}  # 합친 화자는 평균 목소리 목록에서도 빠짐
    assert {t.speaker for t in out.turns} == {"A", "B", "C"}
    assert [t for t in out.turns if t.start == 400.0][0].speaker == "B"  # 가장 가까운 B로
    assert Turn(100.0, 202.0, "B") in out.turns  # B 사이에 끼었던 X 조각이 B로 이어짐


def test_speaker_with_enough_speech_is_kept():
    quiet = Diarization([Turn(0.0, 600.0, "A"), Turn(600.0, 612.0, "X")], {"A": CENTROIDS["A"], "X": CENTROIDS["X"]})
    assert len(merge_small_speakers(quiet).centroids) == 2  # 전체의 2%여도 10초 이상 말했으면 실제 화자로 봄
    short = Diarization([Turn(0.0, 30.0, "A"), Turn(30.0, 32.0, "X")], {"A": CENTROIDS["A"], "X": CENTROIDS["X"]})
    assert len(merge_small_speakers(short).centroids) == 2  # 짧은 녹음: 2초여도 전체의 6%라 남김


def test_merge_never_goes_below_min_speakers():
    tiny = Diarization([Turn(0.0, 300.0, "A"), Turn(300.0, 302.0, "X")], {"A": CENTROIDS["A"], "X": CENTROIDS["X"]})
    assert len(merge_small_speakers(tiny).centroids) == 1
    assert len(merge_small_speakers(tiny, min_speakers=2).centroids) == 2
    assert merge_small_speakers(Diarization([Turn(0.0, 1.0, "A")], {})).turns == [Turn(0.0, 1.0, "A")]


class MaskedEmbedding:
    """pyannote 임베딩 모델 흉내: 특징 = 소리 평균. 받은 묶음 크기를 기록한다."""

    dimension = 1

    def __init__(self):
        self.batch_sizes = []

    def __call__(self, waveforms: torch.Tensor, masks=None) -> np.ndarray:
        self.batch_sizes.append(len(waveforms))
        return waveforms[:, 0, :].mean(dim=1, keepdim=True).numpy()


def masked_batch(active: list[bool]):
    waveforms = torch.arange(len(active), dtype=torch.float32)[:, None, None].repeat(1, 1, 4)
    masks = torch.tensor([[1.0, 0.0] if a else [0.0, 0.0] for a in active])
    return waveforms, masks


def test_silent_slots_are_not_computed_and_come_back_as_nan():
    model = MaskedEmbedding()
    out = SkipSilentEmbedding(model)(*masked_batch([True, False, True, False]))
    assert model.batch_sizes == [2]
    assert out[0, 0] == 0.0 and out[2, 0] == 2.0
    assert np.isnan(out[1]).all() and np.isnan(out[3]).all()


def test_all_silent_batch_skips_the_model():
    model = MaskedEmbedding()
    out = SkipSilentEmbedding(model)(*masked_batch([False, False]))
    assert model.batch_sizes == [] and out.shape == (2, 1) and np.isnan(out).all()


def test_without_masks_or_silence_the_model_is_called_as_is():
    model = MaskedEmbedding()
    wrapper = SkipSilentEmbedding(model)
    waveforms, masks = masked_batch([True, True])
    assert wrapper(waveforms, masks).tolist() == [[0.0], [1.0]]
    assert wrapper(waveforms).tolist() == [[0.0], [1.0]]  # Diarizer.embedder는 마스크 없이 부른다
    assert model.batch_sizes == [2, 2]
    assert wrapper.dimension == 1  # 나머지 속성은 원래 모델 것을 그대로 보인다
