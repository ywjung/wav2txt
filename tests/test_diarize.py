"""Diarizer.embedder: 문장 구간을 고정 길이로 만들어 묶어 계산하는지 (실제 모델 없이 확인)."""

from types import SimpleNamespace

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.diarize import EMBED_WINDOW, Diarizer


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
