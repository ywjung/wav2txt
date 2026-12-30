"""자신 없는 곳의 앞뒤만 잘라 한 번 더 받아쓰고, 처음과 다르게 나온 말을 찾는다.

공개 낭독 음성을 전화 음질로 바꿔 재 보니(숫자를 뺀 84곳) 두 번 다르게 나온 30곳은 27곳(90%)이, 같게 나온 54곳은 8곳(15%)이 틀렸다.
그러나 다르게 나온 30곳 가운데 다시 들은 것이 맞은 곳은 11곳뿐이라, 대본은 고치지 않고 둘 다 보여 주기만 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

from wav2txt.audio import SAMPLE_RATE
from wav2txt.checks import Doubt, doubts, missing_speech
from wav2txt.models import Word
from wav2txt.number_check import same_numbers
from wav2txt.pipeline import Result

# 자신 없는 말의 앞뒤로 함께 들을 길이(초). 길게 들려주면 처음과 같은 앞뒤 말을 듣고 같은 실수를 되풀이한다: 가까운 곳들을 20초까지
# 한 조각으로 묶었더니 걸린 시간은 같은데 틀린 35곳 중 27곳이 아니라 20곳만 다르게 나왔다
MARGIN = 2.5
GAP_MARGIN = 0.2  # 글이 없는 곳은 옆의 말이 섞이지 않게 거의 그 자리만 듣는다
# 두 번 잰 단어의 시각은 조금 어긋난다. 말이 어긋난 자리에 있어도 같은 말이면 같게 들은 것이다
NEAR = 0.3
CENTER = 0.1


def _bare(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower())


def _difference(place: Doubt, words: Sequence[Word]) -> str | None:
    """다시 들은 말. 처음과 같으면 None."""
    near = [w for w in words if w.end > place.start - NEAR and w.start < place.end + NEAR]
    here = [w for w in near if place.start - CENTER <= (w.start + w.end) / 2 <= place.end + CENTER]
    here = here or [w for w in near if w.end > place.start and w.start < place.end]
    text = " ".join(w.text.strip() for w in here)
    if place.number:  # 옆에 있는 수와 견주지 않게 그 자리의 말만 본다
        before = "".join(f"{w.text.strip()} " for w in words if here and w.end <= here[0].start)
        after = "".join(f" {w.text.strip()}" for w in words if here and w.start >= here[-1].end)
        same = same_numbers(place.line, *place.span, before + text + after, len(before), len(before + text))
    else:
        same = _bare(place.text) in _bare("".join(w.text for w in near))
    return None if same else text


def hear_again(
    listen: Callable[[list[np.ndarray]], Sequence[Sequence[Word]]], audio: np.ndarray, result: Result
) -> dict[float, str]:
    """{시작 시각: 다시 들은 말}. 처음과 같게 들린 곳은 뺀다. 대본에 글이 없는 곳은 무언가 들렸을 때만 넣는다.

    listen은 짧은 소리 조각들을 받아써 조각마다 단어들(시간은 그 조각의 시작 기준)을 돌려준다.
    """
    end = len(audio) / SAMPLE_RATE
    unsure, silent = doubts(result.utterances), missing_speech(result.turns, result.words)
    around = [(place.start - MARGIN, place.end + MARGIN) for place in unsure]
    around += [(start - GAP_MARGIN, stop + GAP_MARGIN) for start, stop in silent]
    if not around:
        return {}
    spans = [(max(0.0, lo), min(end, hi)) for lo, hi in around]
    heard = listen([audio[round(lo * SAMPLE_RATE) : round(hi * SAMPLE_RATE)] for lo, hi in spans])
    placed = [
        [Word(w.text, w.start + lo, w.end + lo, w.confidence) for w in words if w.text.strip()]
        for (lo, _), words in zip(spans, heard, strict=True)
    ]
    second: dict[float, str] = {}
    for place, words in zip(unsure, placed):
        text = _difference(place, words)
        if text is not None:
            second[place.start] = text
    for (start, _), words in zip(silent, placed[len(unsure) :]):
        if text := " ".join(w.text.strip() for w in words):
            second[start] = text
    return second
