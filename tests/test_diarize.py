"""Diarizer.embedder: 문장 구간을 고정 길이로 만들어 묶어 계산하는지 (실제 모델 없이 확인)."""

from types import SimpleNamespace

import numpy as np
import pytest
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


def test_merged_speaker_does_not_leave_a_fake_overlap():
    talk = long_talk(4.0)
    talk.speech = [Turn(0.0, 100.0, "A"), Turn(100.0, 152.0, "B"), Turn(150.0, 152.0, "X"), Turn(300.0, 305.0, "C")]

    out = merge_small_speakers(talk)

    assert out.speech == [Turn(0.0, 100.0, "A"), Turn(100.0, 152.0, "B"), Turn(300.0, 305.0, "C")]  # X가 B로 합쳐져 겹침이 사라짐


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


def test_segmentation_step_moves_the_window_inference_too():
    from types import SimpleNamespace

    from wav2txt.diarize import set_segmentation_step

    pipeline = SimpleNamespace(segmentation_step=0.1, _segmentation=SimpleNamespace(duration=10.0, step=1.0))
    set_segmentation_step(pipeline, 0.2)
    assert pipeline.segmentation_step == 0.2 and pipeline._segmentation.step == 2.0  # 10초 창을 2초씩
    other = SimpleNamespace(_segmentation=None)  # pyannote 모양이 다르면 건드리지 않는다
    set_segmentation_step(other, 0.2)
    assert not hasattr(other, "segmentation_step")


def test_only_long_recordings_use_the_wider_step():
    from types import SimpleNamespace

    from wav2txt.diarize import LONG_AUDIO_SECONDS, LONG_SEGMENTATION_STEP

    steps = []

    class FakePipeline:
        segmentation_step = 0.1
        _segmentation = SimpleNamespace(duration=10.0, step=1.0)

        def __call__(self, *_args, **_kwargs):
            steps.append(self._segmentation.step)
            class Empty(list):  # pyannote Annotation처럼 (구간, 화자)를 돌고 labels()가 있다
                def labels(self):
                    return []

            return SimpleNamespace(exclusive_speaker_diarization=[], speaker_diarization=Empty(), speaker_embeddings=None)

    diarizer = Diarizer.__new__(Diarizer)
    diarizer.pipeline, diarizer.default_step = FakePipeline(), 0.1
    for seconds in (120, LONG_AUDIO_SECONDS, 60):
        diarizer.diarize(np.zeros(int(seconds * 16000), dtype=np.float32))
    assert steps == [1.0, LONG_SEGMENTATION_STEP * 10.0, 1.0]  # 짧은 녹음은 모델 기본값으로 되돌린다


def test_short_recordings_with_automatic_count_use_a_higher_fa():
    from wav2txt.diarize import SHORT_AUDIO_FA, SHORT_AUDIO_SECONDS

    used = []

    class FakePipeline:
        clustering = SimpleNamespace(Fa=0.07)

        def __call__(self, *_args, **_kwargs):
            used.append(self.clustering.Fa)

            class Empty(list):
                def labels(self):
                    return []

            return SimpleNamespace(exclusive_speaker_diarization=[], speaker_diarization=Empty(), speaker_embeddings=None)

    diarizer = Diarizer.__new__(Diarizer)
    diarizer.pipeline, diarizer.default_step, diarizer.default_fa = FakePipeline(), None, 0.07
    for seconds, count in ((30, None), (SHORT_AUDIO_SECONDS, None), (30, 2), (SHORT_AUDIO_SECONDS + 1, None)):
        diarizer.diarize(np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32), num_speakers=count)
    # 2분 이하·자동만 올리고, 화자 수를 지정하거나 길면 모델 기본값으로 되돌린다
    assert used == [SHORT_AUDIO_FA, SHORT_AUDIO_FA, 0.07, 0.07]


def test_known_count_merges_smallest_speakers_down_to_the_count():
    # 화자 수를 지정하면 VBx에 강제하지 않고(최소 그 수로 자동), 말이 가장 적은 화자부터 합쳐 그 수로 맞춘다.
    # 전화 녹음에서 2명을 강제하자 상담원·고객을 한 명으로 묶고 배경 목소리를 둘째 화자로 남긴 일이 있었다.
    calls = []

    class Annotation(list):
        def labels(self):
            return ["A", "B", "C"]

    class FakePipeline:
        clustering = SimpleNamespace(Fa=0.07)

        def __call__(self, _file, **kwargs):
            calls.append(kwargs)
            segs = [(SimpleNamespace(start=0.0, end=60.0), "A"), (SimpleNamespace(start=60.0, end=120.0), "B"),
                    (SimpleNamespace(start=120.0, end=126.0), "C")]
            vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
            return SimpleNamespace(exclusive_speaker_diarization=segs, speaker_diarization=Annotation(segs),
                                   speaker_embeddings=vectors)

    diarizer = Diarizer.__new__(Diarizer)
    diarizer.pipeline, diarizer.default_step, diarizer.default_fa = FakePipeline(), None, 0.07
    out = diarizer.diarize(np.zeros(16000, dtype=np.float32), num_speakers=2)
    assert calls[-1]["min_speakers"] == 2 and calls[-1]["max_speakers"] is None and "num_speakers" not in calls[-1]
    assert set(out.centroids) == {"A", "B"}
    assert out.turns == [Turn(0.0, 60.0, "A"), Turn(60.0, 120.0, "B"), Turn(120.0, 126.0, "A")]  # C(6초) → 가장 비슷한 A
    diarizer.diarize(np.zeros(16000, dtype=np.float32), min_speakers=2, max_speakers=4)
    assert calls[-1]["min_speakers"] == 2 and calls[-1]["max_speakers"] == 4


# ---------------------------------------------------------------- 메모리가 모자랄 때


class LimitedPipeline:
    """묶음이 limit보다 크면 메모리 부족 오류를 내는 가짜 pyannote 파이프라인."""

    embedding_batch_size = segmentation_batch_size = 32

    def __init__(self, limit, error=torch.OutOfMemoryError("CUDA out of memory")):
        self.limit, self.error, self.tried = limit, error, []

    def __call__(self, *_args, **_kwargs):
        self.tried.append((self.segmentation_batch_size, self.embedding_batch_size))
        if self.embedding_batch_size > self.limit:
            raise self.error
        segments = [(SimpleNamespace(start=0.0, end=1.0), "A")]
        annotation = type("Annotation", (list,), {"labels": lambda self: ["A"]})(segments)
        return SimpleNamespace(
            exclusive_speaker_diarization=segments, speaker_diarization=annotation, speaker_embeddings=None
        )


def limited(pipeline):
    diarizer = Diarizer.__new__(Diarizer)
    diarizer.pipeline, diarizer.default_step = pipeline, None
    diarizer.default_batch, diarizer.device = 32, torch.device("cpu")
    return diarizer


SECOND = np.zeros(SAMPLE_RATE, dtype=np.float32)


@pytest.mark.parametrize("error", [torch.OutOfMemoryError("CUDA out of memory"), MemoryError("batch_size ( 32) is probably too large.")])
def test_out_of_memory_retries_with_smaller_batches(error):
    pipeline = LimitedPipeline(limit=1, error=error)
    diarizer, stages = limited(pipeline), []
    assert diarizer.diarize(SECOND, progress=stages.append).turns == [Turn(0.0, 1.0, "A")]
    assert pipeline.tried == [(32, 32), (8, 8), (1, 1)]
    assert [s for s in stages if "메모리" in s] == ["메모리가 모자라 조금씩 나눠 다시 하는 중"] * 2

    pipeline.limit = 32  # 다른 프로그램이 GPU를 놓아주었으면 다음 녹음은 원래 묶음으로 돌아간다
    diarizer.diarize(SECOND)
    assert pipeline.tried[-1] == (32, 32)


def test_out_of_memory_at_the_smallest_batch_is_raised():
    pipeline = LimitedPipeline(limit=0)
    with pytest.raises(torch.OutOfMemoryError):
        limited(pipeline).diarize(SECOND)
    assert [b for _, b in pipeline.tried] == [32, 8, 1]


def test_other_errors_are_not_retried():
    pipeline = LimitedPipeline(limit=0, error=RuntimeError("shape mismatch"))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        limited(pipeline).diarize(SECOND)
    assert len(pipeline.tried) == 1


def test_sentence_check_uses_the_batch_that_fitted():
    model = FakeEmbedding()
    pipeline = SimpleNamespace(_embedding=model, embedding_batch_size=1)  # 화자 분리가 1로 줄여 성공한 뒤
    diarizer = Diarizer.__new__(Diarizer)
    diarizer.pipeline = pipeline
    diarizer.embedder(np.ones(4 * SAMPLE_RATE, dtype=np.float32))([(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])
    assert [shape[0] for shape in model.shapes] == [1, 1, 1]


def test_speaker_without_a_voice_is_not_the_closest_one():
    # pyannote는 소리만 겹치고 목소리를 구하지 못한 화자의 평균 목소리를 0으로 채운다. 0과의 거리가 NaN이 되어,
    # 순서가 앞이면 비슷한 화자를 두고 그 화자에 합쳐졌다
    voices = {"A": np.zeros(2), "B": np.array([1.0, 0.0]), "C": np.array([0.9, 0.1]), "D": np.array([0.0, 1.0])}
    turns = [Turn(0, 100, "A"), Turn(100, 200, "B"), Turn(200, 201, "C"), Turn(201, 300, "D")]
    merged = merge_small_speakers(Diarization(turns, voices, turns))
    assert [t.speaker for t in merged.turns] == ["A", "B", "D"]
