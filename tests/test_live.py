"""마이크 실시간 받아쓰기: 쉼에서 조각을 자르고, 조각마다 받아쓴 단어를 원래 시간으로 옮기는지."""

import numpy as np
import pytest

from wav2txt.audio import SAMPLE_RATE
from wav2txt.live import MAX_SEGMENT_SECONDS, LiveSession, PauseSegmenter
from wav2txt.models import Word

RNG = np.random.default_rng(0)


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return (0.0005 * RNG.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)


def segments_of(audio: np.ndarray, step: float = 0.25) -> list[tuple[float, float]]:
    segmenter = PauseSegmenter()
    n = int(step * SAMPLE_RATE)
    out = []
    for i in range(0, len(audio), n):
        out += segmenter.push(audio[i : i + n])
    out += segmenter.flush()
    return [(s / SAMPLE_RATE, e / SAMPLE_RATE) for s, e in out]


def test_splits_at_pauses_but_not_at_short_gaps():
    # 말 1~3초, 쉼 1초, 말 4~5.5초, 0.3초 틈, 말 5.8~6.8초, 쉼 2초
    audio = np.concatenate([quiet(1), tone(2), quiet(1), tone(1.5), quiet(0.3), tone(1), quiet(2)])
    segs = segments_of(audio)
    assert len(segs) == 2
    (s1, e1), (s2, e2) = segs
    assert 0.6 <= s1 < 1.0 and 3.0 < e1 <= 3.4
    assert 3.6 <= s2 < 4.0 and 6.8 < e2 <= 7.2


def test_segment_is_emitted_as_soon_as_the_pause_is_heard():
    segmenter = PauseSegmenter()
    assert segmenter.push(np.concatenate([quiet(0.5), tone(1.0)])) == []  # 아직 말하는 중
    assert len(segmenter.push(quiet(0.6))) == 1  # 0.5초 쉼을 들으면 바로 나온다


def test_long_speech_without_pause_is_cut():
    segs = segments_of(np.concatenate([quiet(0.5), tone(40)]))
    assert len(segs) >= 3
    assert all(e - s <= MAX_SEGMENT_SECONDS + 0.5 for s, e in segs)
    for (_, e1), (s2, _) in zip(segs, segs[1:]):
        assert s2 >= e1 - 1e-9  # 강제로 자른 곳은 겹치지 않는다(같은 말을 두 번 받아쓰지 않게)


def test_silence_and_tiny_clicks_are_skipped():
    click = np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32) + 0.2
    assert segments_of(np.concatenate([quiet(3), click, quiet(3)])) == []
    assert segments_of(np.zeros(SAMPLE_RATE * 2, dtype=np.float32)) == []


def test_flush_returns_speech_still_in_progress():
    assert len(segments_of(np.concatenate([quiet(0.5), tone(2)]))) == 1


class FakeTranscriber:
    def __init__(self):
        self.lengths = []

    def __call__(self, audio):
        self.lengths.append(len(audio) / SAMPLE_RATE)
        n = len(self.lengths)
        return [Word(f"말{n}", 0.4, 0.8), Word("끝.", 0.9, 1.2)]


def test_session_shifts_word_times_and_collects_lines():
    transcribe = FakeTranscriber()
    session = LiveSession(transcribe)
    first = session.feed(np.concatenate([quiet(1), tone(1), quiet(1)]))
    assert [line["text"] for line in first] == ["말1 끝."]
    assert session.feed(tone(1)) == []  # 말하는 중
    audio = session.finish()  # 남은 말도 받아쓴다
    assert len(audio) == 4 * SAMPLE_RATE and session.closed
    assert [line["text"] for line in session.lines] == ["말1 끝.", "말2 끝."]
    start = first[0]["start"]
    assert 0.7 + 0.4 - 0.01 <= start <= 1.0 + 0.4  # 조각 시작(약 0.7초) + 단어 시간
    assert session.words[0].start == pytest.approx(start) and len(session.words) == 4
    assert session.transcribe_seconds >= 0


def test_session_rejects_audio_after_finish_and_beyond_max_length():
    session = LiveSession(FakeTranscriber(), max_seconds=2)
    session.feed(quiet(1.5))
    with pytest.raises(ValueError):
        session.feed(quiet(1))
    session.finish()
    with pytest.raises(ValueError):
        session.feed(quiet(0.1))


def test_long_speech_limit_counts_from_speech_start():
    # 14초 조용함 뒤 쉼 없이 말함. 말 시작 13초쯤에 조금 작아지는 곳이 있다(자를 자리, 말소리로는 남음)
    dip = (0.3 * tone(0.2)).astype(np.float32)
    segs = segments_of(np.concatenate([quiet(14), tone(13), dip, tone(10), quiet(1)]))
    assert 26.9 <= segs[0][1] <= 27.3  # 말 시작(14초) + 13초 근처. 조용한 구간부터 세면 그 전에 잘린다


def test_failed_chunk_keeps_audio_once_and_recording_goes_on():
    calls = []

    def flaky(audio):
        calls.append(len(audio))
        if len(calls) == 1:
            raise RuntimeError("MPS out of memory")
        return [Word("네.", 0.3, 0.5)]

    session = LiveSession(flaky)
    chunk = np.concatenate([quiet(0.5), tone(1), quiet(1)])
    assert session.feed(chunk) == []  # 실패해도 예외를 올리지 않는다(올리면 보낸 쪽이 같은 소리를 다시 보낸다)
    assert len(session.errors) == 1 and "MPS out of memory" in session.errors[0]
    assert session.duration == 2.5  # 소리는 정확히 한 번 저장된다
    lines = session.feed(chunk)
    assert [line["text"] for line in lines] == ["네."]
    assert session.duration == 5.0 and lines[0]["start"] > 2.5  # 뒤 조각 시간이 밀리지 않는다


def test_digital_silence_does_not_hide_pauses():
    # 마이크를 켠 직후나 음소거한 동안에는 값이 정확히 0인 소리가 온다. 이것을 배경 소음 크기로 삼으면
    # 그 뒤의 보통 소음(-50dBFS)이 모두 말소리로 보여, 몇 분 동안 쉼을 못 찾고 15초마다 말 중간을 잘랐다
    rng = np.random.default_rng(1)

    def room(seconds):
        return (0.003 * rng.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)

    def zeros(seconds):
        return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)

    def talk():
        return [part for _ in range(4) for part in (tone(3) + room(3), room(1))]

    audio = np.concatenate([zeros(0.313), room(0.5), *talk(), zeros(2.007), room(0.5), *talk()])
    lengths = [end - start for start, end in segments_of(audio)]
    assert len(lengths) == 8 and max(lengths) < 4.5  # 말 3초 + 앞뒤 여유


def test_speech_right_after_digital_silence_is_not_missed():
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert len(segments_of(np.concatenate([silence, tone(2), silence, tone(2), silence]))) == 2
