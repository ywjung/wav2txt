"""긴 오디오 분할(transcribe.split_points)과 CLI 진행·시간 표시 시험 (모델 없이)."""

import numpy as np
import pytest
import torch

from wav2txt.cli import ProgressLog, timing_summary
from wav2txt.models import Word
from wav2txt.transcribe import SAMPLE_RATE, WINDOW_OVERLAP_SECONDS, Transcriber, join_point, join_windows, split_points

SR = SAMPLE_RATE


def noise(seconds, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * SR)) * 0.1).astype(np.float32)


def test_short_audio_is_one_window():
    audio = noise(30)
    assert split_points(audio, window=60) == [0, len(audio)]


def test_cuts_land_in_silence_before_target():
    # 52~53초에 무음 → 60초 창, 10초 탐색이면 그 무음에서 잘라야 한다
    audio = np.concatenate([noise(52), np.zeros(SR, dtype=np.float32), noise(40, seed=1)])
    points = split_points(audio, window=60, search=10)
    assert len(points) == 3 and points[-1] == len(audio)
    assert 52 * SR <= points[1] <= 53 * SR


def test_windows_never_exceed_limit_and_cover_everything():
    audio = noise(25 * 60)
    points = split_points(audio, window=300, search=10)
    assert points[0] == 0 and points[-1] == len(audio)
    sizes = np.diff(points)
    assert (sizes <= 300 * SR).all() and (sizes[:-1] >= 290 * SR).all()
    assert len(points) - 1 == 6  # 25분 / (약 4분 50초~5분)


def test_progress_log_throttles_percent_updates():
    lines, now = [], [0.0]
    log = ProgressLog(interval=5.0, clock=lambda: now[0], write=lines.append)
    log("받아쓰는 중 (0/3)")
    log("받아쓰는 중 (1/3)")  # 같은 단계, 5초 안 → 생략
    now[0] = 6.0
    log("받아쓰는 중 (2/3)")  # 5초 지남 → 기록
    log("화자 분리 중 · 목소리 특징 추출 10%")  # 단계 바뀜 → 바로 기록
    log("화자 분리 중 · 목소리 특징 추출 20%")  # 생략
    assert lines == ["받아쓰는 중 (0/3)...", "받아쓰는 중 (2/3)...", "화자 분리 중 · 목소리 특징 추출 10%..."]


def test_timing_summary_lists_each_stage():
    text = timing_summary({"load_asr": 2.0, "load_diarization": 1.0, "transcribe": 5.5, "diarize": 11.2}, 20.4)
    assert text == "모델 불러오기 3.0초 · 받아쓰기(TXT 변환) 5.5초 · 화자 분리 11.2초 · 합계 20.4초"


def test_join_point_avoids_words_in_either_window():
    before = [Word("a", 85.0, 99.0), Word("b", 99.2, 100.6)]
    after = [Word("b", 99.3, 100.7), Word("c", 101.5, 109.0)]
    t = join_point(before, after, cut=100.0, reach=7.5)
    assert 100.7 < t < 101.5  # 두 구간 모두 단어가 없는 곳 (b와 c 사이)
    assert join_point([], [], cut=100.0, reach=7.5) == 100.0
    speech = [Word("x", 90.0, 110.0)]  # 쉼 없이 이어진 말이면 원래 경계
    assert join_point(speech, speech, cut=100.0, reach=7.5) == 100.0


def test_join_windows_keeps_each_word_once():
    before = [Word("하나", 90.0, 91.0), Word("둘", 99.0, 99.8), Word("셋", 102.0, 103.0)]  # 셋: 뒤 구간 몫
    after = [Word("둘", 99.1, 99.9), Word("셋", 102.1, 103.0), Word("넷", 110.0, 111.0)]
    words = join_windows([before, after], [100.0], reach=7.5)
    assert [w.text for w in words] == ["하나", "둘", "셋", "넷"]


class WindowedFake(Transcriber):
    """모델 없이: 구간마다 받은 소리의 (시작, 끝) 시각과, 1초마다 단어 하나(원래 시각 이름)를 돌려준다."""

    def __init__(self):
        self.calls = []
        self.model = type("M", (), {"device": type("D", (), {"type": "cpu"})()})()

    def _transcribe_window(self, audio, language, transcript_mode):
        self.calls.append(len(audio) / SR)
        return "", [Word("w", t + 0.2, t + 0.8) for t in range(int(len(audio) / SR))]


def test_long_audio_windows_overlap_and_words_are_not_doubled():
    fake = WindowedFake()
    audio = noise(25 * 60)
    _, words = fake.transcribe(audio, window=600)
    assert len(fake.calls) == 3
    # 가운데 구간은 앞뒤로, 첫·끝 구간은 한쪽으로만 더 받아쓴다
    assert fake.calls[1] > fake.calls[0] and abs(fake.calls[1] - (600 + 2 * WINDOW_OVERLAP_SECONDS)) < 10
    starts = [w.start for w in words]
    assert starts == sorted(starts) and abs(len(words) - 25 * 60) <= 2
    gaps = np.diff(starts)  # 구간마다 단어 위치가 조금 어긋나도, 이은 곳에서 겹치거나(<0.4초) 빠지지(>1.6초) 않는다
    assert gaps.min() >= 0.4 and gaps.max() <= 1.6


class OutOfMemoryFake(WindowedFake):
    """GPU 메모리가 limit초보다 긴 구간을 받아쓰지 못하는 것처럼 동작한다 (CUDA처럼 torch.OutOfMemoryError)."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def _transcribe_window(self, audio, language, transcript_mode):
        if len(audio) / SR > self.limit:
            self.calls.append(-1)
            raise torch.OutOfMemoryError("CUDA out of memory")
        return super()._transcribe_window(audio, language, transcript_mode)


def test_window_is_halved_when_gpu_memory_runs_out():
    fake = OutOfMemoryFake(limit=400)
    _, words = fake.transcribe(noise(25 * 60), window=600)
    assert -1 in fake.calls  # 한 번 이상 메모리가 모자랐고
    assert all(c <= 400 for c in fake.calls if c > 0)  # 줄인 구간으로 다시 받아썼다
    starts = [w.start for w in words]
    assert starts == sorted(starts) and abs(len(words) - 25 * 60) <= 4
    gaps = np.diff(starts)
    assert gaps.min() >= 0.4 and gaps.max() <= 1.6


def test_out_of_memory_is_raised_when_window_cannot_shrink_more():
    fake = OutOfMemoryFake(limit=30)
    with pytest.raises(torch.OutOfMemoryError):
        fake.transcribe(noise(5 * 60), window=600)


def test_other_errors_are_not_retried():
    fake = WindowedFake()
    fake._transcribe_window = lambda *a: (_ for _ in ()).throw(ValueError("bad input"))
    with pytest.raises(ValueError):
        fake.transcribe(noise(60), window=600)


def test_memory_held_by_the_failed_attempt_is_freed_before_retrying():
    import weakref

    class Tensor:  # GPU 텐서 흉내: 실패한 시도의 스택이 붙들고 있으면 살아 있다
        pass

    held = []

    class Fake(OutOfMemoryFake):
        def _transcribe_window(self, audio, language, transcript_mode):
            alive.append(sum(ref() is not None for ref in held))
            tensor = Tensor()
            held.append(weakref.ref(tensor))
            return super()._transcribe_window(audio, language, transcript_mode)

    alive = []
    Fake(limit=200).transcribe(noise(600), window=600)
    assert max(alive) == 0  # 다시 받아쓸 때 앞 시도의 텐서가 하나도 남지 않는다


# ---------------------------------------------------------------- 짧은 조각 여럿을 한꺼번에 받아쓰기


class ClipsFake(WindowedFake):
    """조각마다 '길이(초)'를 적은 단어 하나를 돌려준다. fits개보다 많이 넣으면 GPU 메모리가 모자란다."""

    def __init__(self, fits=100):
        super().__init__()
        self.fits, self.groups = fits, []

    def _transcribe_together(self, clips, language, transcript_mode):
        self.groups.append([len(clip) // SR for clip in clips])
        if len(clips) > self.fits:
            raise RuntimeError("MPS backend out of memory")
        return [[Word(str(len(clip) // SR), 0.0, 1.0)] for clip in clips]


def clips(*seconds):
    return [np.zeros(s * SR, dtype=np.float32) for s in seconds]


def texts(found):
    return [" ".join(w.text for w in words) for words in found]


def test_clips_of_similar_length_are_transcribed_together_and_come_back_in_order():
    fake = ClipsFake()
    lengths = [9, 3, 8, 4, 7, 5, 6, 3, 0, 12]
    assert texts(fake.transcribe_clips(clips(*lengths))) == [str(s) if s else "" for s in lengths]
    assert fake.groups == [[3, 3, 4, 5, 6, 7, 8, 9], [12]]


def test_a_long_clip_goes_the_way_of_a_recording():
    # 조각 하나가 길면 모델 안에서 여러 줄로 나뉘어, 함께 넣은 만큼 메모리를 더 쓴다
    fake = ClipsFake()
    found = fake.transcribe_clips(clips(4, 700, 5))
    assert fake.groups == [[4, 5]] and len(fake.calls) == 2 and max(fake.calls) < 700
    assert len(found[1]) > 690 and texts(found)[::2] == ["4", "5"]


def test_fewer_clips_are_put_together_when_gpu_memory_runs_out():
    fake = ClipsFake(fits=3)
    lengths = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert texts(fake.transcribe_clips(clips(*lengths))) == [str(s) for s in lengths]
    assert [len(group) for group in fake.groups] == [8, 4, 2, 2, 2, 2, 1]


def test_a_single_clip_that_does_not_fit_is_an_error():
    with pytest.raises(RuntimeError, match="out of memory"):
        ClipsFake(fits=0).transcribe_clips(clips(3, 4))
