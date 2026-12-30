"""한 번 더 듣기: 자신 없는 곳만 잘라 다시 받아쓰고 처음과 다르게 나온 말을 남긴다 (대화는 지어냈다)."""

import numpy as np
from test_checks import result, said

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Turn, Word
from wav2txt.second_hearing import hear_again


class Ear:
    """녹음의 어느 자리를 들려줘도 그 자리에 놓인 말을 적는 가짜 모델. 소리의 값이 곧 시각(초)이다."""

    def __init__(self, *words):
        self.words = [Word(text, start, end) for start, end, text in words]
        self.clips, self.calls = [], 0

    def __call__(self, clips):
        self.calls += 1
        return [self.hear(clip) for clip in clips]

    def hear(self, clip):
        start, end = float(clip[0]), float(clip[-1])
        self.clips.append((round(start, 1), round(end, 1)))
        return [Word(w.text, w.start - start, w.end - start) for w in self.words if start <= w.start and w.end <= end]


def recording(seconds=60):
    return np.arange(seconds * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE


def test_only_what_was_heard_differently_is_kept():
    line = said("화자1", 10, "의자", ("3개를", 0.2), "샀는데", ("등받이가", 0.3), "자꾸", ("흔들려요.", 0.3))
    ear = Ear((10, 10.9, "의자"), (11, 11.9, "세 개를"), (12, 12.9, "샀는데"), (13, 13.4, "등"), (13.4, 13.9, "바지가"), (14, 14.9, "자꾸"), (15, 15.9, "흔들려요"))
    assert hear_again(ear, recording(), result(line)) == {13: "등 바지가"}


def test_a_number_heard_as_another_number_is_kept():
    line = said("화자1", 10, "의자", ("3개를", 0.2), "샀어요")
    assert hear_again(Ear((11, 11.9, "23개를")), recording(), result(line)) == {11: "23개를"}


def test_nothing_heard_the_second_time_is_a_difference_too():
    line = said("화자1", 10, "그", ("등받이가", 0.2), "그래요")
    assert hear_again(Ear((10, 10.9, "그"), (12, 12.9, "그래요")), recording(), result(line)) == {11: ""}


def test_each_place_is_heard_with_only_a_little_around_it():
    # 가까운 곳을 묶어 길게 들려주면 처음과 같은 앞뒤 말을 듣고 같은 실수를 되풀이한다
    ear = Ear()
    hear_again(ear, recording(), result(said("화자1", 1, ("등받이가", 0.2), "자꾸", "이렇게", ("흔들려요", 0.2)), said("화자1", 58, ("팔걸이도", 0.2))))
    assert ear.clips == [(0, 4.4), (1.5, 7.4), (55.5, 60)]


def test_speech_without_words_is_heard_on_its_own():
    line = said("화자1", 0, "네", "그럼요")
    turns = [Turn(0, 2, "화자1"), Turn(20, 23, "화자2"), Turn(30, 33, "화자2")]
    ear = Ear((20.5, 21, "여보세요?"), (24, 25, "다른 말"))
    assert hear_again(ear, recording(), result(line, turns=turns)) == {20: "여보세요?"}
    assert ear.clips == [(19.8, 23.2), (29.8, 33.2)]


def test_all_places_are_handed_over_at_once():
    # 한 곳씩 들으면 처음 받아쓰기보다 오래 걸린다
    line = said("화자1", 0, ("의자가", 0.2), "네", ("책상이", 0.2))
    ear = Ear((0, 0.9, "의자를"), (2, 2.9, "책상이"), (20.5, 21, "여보세요?"))
    assert hear_again(ear, recording(), result(line, turns=[Turn(0, 3, "화자1"), Turn(20, 23, "화자2")])) == {0: "의자를", 20: "여보세요?"}
    assert ear.calls == 1 and len(ear.clips) == 3


def test_a_sure_recording_is_not_heard_again():
    ear = Ear()
    assert hear_again(ear, recording(), result(said("화자1", 0, "네", "그럼요"))) == {} and ear.calls == 0
