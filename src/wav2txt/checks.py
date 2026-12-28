"""변환한 뒤 사람이 들어 볼 곳을 찾는다: 자신 없는 숫자, 대본에 없는 말소리, 스쳐 간 목소리, 요약에만 있는 숫자.

틀린 곳을 모두 찾지는 못한다. 짧은 시간에 먼저 볼 곳을 고르는 데 쓴다. 맞는 것까지 많이 짚으면 아무도 보지 않으므로,
통화마다 스무 개쯤 나오는 자신 없는 단어는 확인할 곳에 넣지 않고 따로 준다(doubtful_words).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from wav2txt.assign import BACKCHANNELS
from wav2txt.call_roles import AGENT, CUSTOMER
from wav2txt.models import Turn, Utterance, Word
from wav2txt.number_check import said_numbers, unheard_numbers
from wav2txt.pipeline import Result
from wav2txt.render import render_txt

DOUBT = 0.6  # 확신도가 이보다 낮으면 자신 없는 단어다. 화면(index.html)도 같은 값을 쓴다
# 화자 분리는 말로 보았는데 단어가 없는 곳이 이만큼(초) 이어지면 빠진 말일 수 있다. 정답이 있는 공개 녹음 6개에서 이렇게 찾은
# 16곳 중 13곳에 정말 말이 있었다. 0.5초로 줄이면 63곳으로 늘고, 통화 12개에서도 8곳이 30곳이 된다
MISSING_SECONDS = 1.0
WORD_MARGIN = 0.2  # 단어의 앞뒤로 이만큼은 그 단어의 소리로 본다


@dataclass(frozen=True)
class Place:
    """들어 볼 자리. 요약에만 있는 숫자는 시각을 모른다."""

    at: float | None
    text: str = ""


@dataclass(frozen=True)
class Check:
    title: str
    why: str  # 무엇을 확인하면 되는지
    fact: str = ""
    places: tuple[Place, ...] = ()


def _spread(line: Utterance) -> Iterator[tuple[int, int, Word]]:
    """단어마다 (시작 글자, 끝 글자, 단어). 단어를 한 칸씩 띄어 이은 글에서의 자리다."""
    at = 0
    for word in line.words:
        if text := word.text.strip():
            yield at, at + len(text), word
            at += len(text) + 1


def _numbered(line: Utterance) -> Iterator[tuple[Word, bool]]:
    """단어마다 (단어, 수가 들었는가)."""
    words = list(_spread(line))
    spans = said_numbers(" ".join(word.text.strip() for _, _, word in words))
    for start, end, word in words:
        yield word, any(a < end and start < b for a, b in spans)


def _unsure(word: Word) -> bool:
    return word.confidence is not None and word.confidence < DOUBT


def doubtful_numbers(lines: Sequence[Utterance]) -> list[tuple[float, str]]:
    """모델이 자신 없어 한 숫자의 (시각, 말). 이어서 말한 숫자(전화번호 토막)는 한 곳으로 묶는다."""
    found = []
    for line in lines:
        run: list[Word] = []
        for word, number in [*_numbered(line), (None, False)]:
            if number and _unsure(word):
                run.append(word)
            elif run:
                found.append((run[0].start, " ".join(w.text.strip() for w in run)))
                run = []
    return found


def doubtful_words(lines: Sequence[Utterance]) -> list[tuple[float, str]]:
    """숫자가 아닌 자신 없는 단어의 (시각, 말). 맞장구와 한 글자 말은 들어 볼 값이 적어 뺀다."""
    found = []
    for line in lines:
        for word, number in _numbered(line):
            bare = re.sub(r"[\W_]", "", word.text.lower())
            if _unsure(word) and not number and len(bare) > 1 and bare not in BACKCHANNELS:
                found.append((word.start, word.text.strip()))
    return found


def missing_speech(turns: Sequence[Turn], words: Sequence[Word]) -> list[float]:
    """화자 분리는 말로 보았는데 단어가 없는 곳들의 시작 시각."""
    found = []
    spoken = sorted((w.start - WORD_MARGIN, w.end + WORD_MARGIN) for w in words)
    first = 0  # 아직 지나지 않은 첫 단어. 긴 녹음에서 화자 구간마다 처음부터 훑지 않는다
    for turn in sorted(turns, key=lambda t: t.start):
        while first < len(spoken) and spoken[first][1] <= turn.start:
            first += 1
        at, i = turn.start, first
        while i < len(spoken) and spoken[i][0] < turn.end:
            if spoken[i][0] - at >= MISSING_SECONDS:
                found.append(at)
            at = max(at, spoken[i][1])
            i += 1
        if turn.end - at >= MISSING_SECONDS:
            found.append(at)
    return found


def find_checks(result: Result, lines: Sequence[Utterance], summary: str = "", one_speaker_expected: bool = False) -> list[Check]:
    """녹음 하나에서 확인할 것들. 놓치면 가장 곤란한 것부터. lines는 화자 이름까지 정해 대본에 적은 발화들이다."""
    checks = [Check("주의", "변환할 때 프로그램이 남긴 알림입니다.", warning) for warning in result.warnings]
    if numbers := [summary[a:b] for a, b in unheard_numbers(summary, render_txt(lines))]:
        checks.append(Check(
            "요약에만 있는 숫자", "대본에서 찾지 못한 숫자입니다. 요약이 틀렸는지 대본과 맞춰 보세요.", places=tuple(Place(None, n) for n in numbers),
        ))
    if unsure := doubtful_numbers(lines):
        checks.append(Check("자신 없는 숫자", "모델이 자신 없어 한 숫자입니다. 맞게 받아썼는지 들어 보세요.", places=tuple(Place(*p) for p in unsure)))
    if missing := missing_speech(result.turns, result.words):
        checks.append(Check("대본에 없는 말소리", "말소리로 보이지만 대본에 글이 없습니다. 빠진 말인지 들어 보세요.", places=tuple(map(Place, missing))))
    said = Counter(u.speaker for u in lines)
    if {AGENT, CUSTOMER} <= set(said) and (others := [who for who in said if who not in (AGENT, CUSTOMER)]):
        checks.append(Check(
            "다른 목소리", "상담원과 고객 말고 다른 사람이 말했는지, 한 사람이 둘로 갈렸는지 들어 보세요.",
            " · ".join(f"{who} {said[who]}줄" for who in others), tuple(Place(u.start) for u in lines if u.speaker in others),
        ))
    if not result.words and not result.warnings:
        checks.append(Check("말소리 없음", "대본이 비었습니다. 녹음이 비었거나 잘못된 파일인지 확인하세요."))
    if len(said) == 1 and not result.warnings and not one_speaker_expected:
        checks.append(Check("화자 1명", "여러 사람이 말한 녹음이면 --num-speakers로 사람 수를 정해 다시 변환하세요."))
    return checks
