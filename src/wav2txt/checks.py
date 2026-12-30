"""변환한 뒤 사람이 들어 볼 곳을 찾는다: 다시 들으니 다른 말, 자신 없는 숫자, 대본에 없는 말소리, 스쳐 간 목소리, 요약에만 있는 숫자.

틀린 곳을 모두 찾지는 못한다. 짧은 시간에 먼저 볼 곳을 고르는 데 쓴다. 맞는 것까지 많이 짚으면 아무도 보지 않으므로,
통화마다 열네 곳쯤 나오는 자신 없는 말은 한 번 더 들었을 때 다르게 나온 것만(네다섯 곳, second_hearing.py) 확인할 곳에 넣는다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from wav2txt.assign import BACKCHANNELS
from wav2txt.call_roles import AGENT, CUSTOMER
from wav2txt.models import Turn, Utterance, Word
from wav2txt.number_check import said_numbers, unheard_numbers
from wav2txt.pipeline import Result

DOUBT = 0.6  # 확신도가 이보다 낮으면 자신 없는 단어다. 화면(index.html)도 같은 값을 쓴다
# 화자 분리는 말로 보았는데 단어가 없는 곳이 이만큼(초) 이어지면 빠진 말일 수 있다. 정답이 있는 공개 녹음 6개에서 이렇게 찾은
# 16곳 중 13곳에 정말 말이 있었다. 0.5초로 줄이면 63곳으로 늘고, 통화 12개에서도 8곳이 30곳이 된다
MISSING_SECONDS = 1.0
WORD_MARGIN = 0.2  # 단어의 앞뒤로 이만큼은 그 단어의 소리로 본다
AROUND = 5  # 앞뒤로 함께 보여 줄 단어 수


@dataclass(frozen=True)
class Place:
    """들어 볼 자리. 요약에만 있는 숫자는 시각을 모른다."""

    at: float | None
    text: str = ""
    again: str | None = None  # 한 번 더 들었을 때 다르게 나온 말. 아무 말도 듣지 못했으면 빈 글
    around: str = ""  # 앞뒤에 이어진 말


@dataclass(frozen=True)
class Doubt:
    """모델이 자신 없어 한 말 한 곳. 이어진 단어는 한 곳으로 묶는다."""

    start: float
    end: float
    line: str  # 이 말이 든 발화
    span: tuple[int, int]  # line에서의 자리
    number: bool

    @property
    def text(self) -> str:
        return self.line[slice(*self.span)]

    @property
    def around(self) -> str:
        before, after = self.line[: self.span[0]].split(), self.line[self.span[1] :].split()
        cut = [*(["…"] if len(before) > AROUND else []), *before[-AROUND:], self.text, *after[:AROUND], *(["…"] if len(after) > AROUND else [])]
        return " ".join(cut)


@dataclass(frozen=True)
class Check:
    title: str
    why: str  # 무엇을 확인하면 되는지
    fact: str = ""
    places: tuple[Place, ...] = ()


def count_places(checks: Sequence[Check]) -> int:
    """확인할 곳의 수. 시각이 없는 것(실패, 알림)은 한 곳으로 센다."""
    return sum(max(1, len(check.places)) for check in checks)


def doubts(lines: Sequence[Utterance]) -> list[Doubt]:
    """자신 없는 말들. 맞장구와 한 글자 말은 들어 볼 값이 적어 뺀다. 숫자는 전화번호 토막처럼 이어서 말한 것끼리 묶는다."""
    found: list[Doubt] = []
    for line in lines:
        words = [w for w in line.words if w.text.strip()]
        text = " ".join(w.text.strip() for w in words)
        numbers = said_numbers(text)
        at, last = 0, None
        for word in words:
            start, end = at, at + len(word.text.strip())
            at = end + 1
            number = any(a < end and start < b for a, b in numbers)
            bare = re.sub(r"[\W_]", "", word.text.lower())
            if word.confidence is None or word.confidence >= DOUBT or not (number or (len(bare) > 1 and bare not in BACKCHANNELS)):
                last = None
            elif last is not None and last.number == number:
                last = found[-1] = replace(last, end=word.end, span=(last.span[0], end))
            else:
                last = Doubt(word.start, word.end, text, (start, end), number)
                found.append(last)
    return found


def missing_speech(turns: Sequence[Turn], words: Sequence[Word]) -> list[tuple[float, float]]:
    """화자 분리는 말로 보았는데 단어가 없는 곳들의 (시작, 끝) 시각."""
    found = []
    spoken = sorted((w.start - WORD_MARGIN, w.end + WORD_MARGIN) for w in words)
    first = 0  # 아직 지나지 않은 첫 단어. 긴 녹음에서 화자 구간마다 처음부터 훑지 않는다
    for turn in sorted(turns, key=lambda t: t.start):
        while first < len(spoken) and spoken[first][1] <= turn.start:
            first += 1
        at, i = turn.start, first
        while i < len(spoken) and spoken[i][0] < turn.end:
            if spoken[i][0] - at >= MISSING_SECONDS:
                found.append((at, spoken[i][0]))
            at = max(at, spoken[i][1])
            i += 1
        if turn.end - at >= MISSING_SECONDS:
            found.append((at, turn.end))
    return found


def summary_checks(summary: str, transcript: str) -> list[Check]:
    """요약에서 확인할 것들. transcript는 저장한 대본 TXT의 글이다."""
    numbers = tuple(Place(None, summary[a:b]) for a, b in unheard_numbers(summary, transcript))
    why = "대본에서 찾지 못한 숫자입니다. 요약이 틀렸는지 대본과 맞춰 보세요."
    return [Check("요약에만 있는 숫자", why, places=numbers)] if numbers else []


def find_checks(result: Result, lines: Sequence[Utterance], one_speaker_expected: bool = False) -> list[Check]:
    """녹음 하나에서 확인할 것들. 놓치면 가장 곤란한 것부터. lines는 화자 이름까지 정해 대본에 적은 발화들이다."""
    checks = [Check("주의", "변환할 때 프로그램이 남긴 알림입니다.", warning) for warning in result.warnings]
    unsure, second = doubts(lines), result.second or {}
    for title, number in (("다르게 들린 숫자", True), ("다르게 들린 말", False)):
        if places := tuple(Place(d.start, d.text, second[d.start], d.around) for d in unsure if d.number == number and d.start in second):
            checks.append(Check(title, "자신 없는 곳을 한 번 더 들었더니 다르게 나왔습니다. 대본에는 앞의 것을 적었습니다. 둘 다 틀렸을 수도 있으니 들어 보세요.", places=places))
    if numbers := tuple(Place(d.start, d.text, around=d.around) for d in unsure if d.number and d.start not in second):
        once = "" if result.second is None else " 한 번 더 들었을 때도 같게 나왔습니다."
        checks.append(Check("자신 없는 숫자", f"모델이 자신 없어 한 숫자입니다.{once} 맞게 받아썼는지 들어 보세요.", places=numbers))
    if missing := tuple(Place(start, second.get(start, "")) for start, _ in missing_speech(result.turns, result.words)):
        heard = " 적힌 말은 그 자리만 따로 들은 것이라 틀리기 쉽습니다." if any(place.text for place in missing) else ""
        checks.append(Check("대본에 없는 말소리", f"말소리로 보이지만 대본에 글이 없습니다. 빠진 말인지 들어 보세요.{heard}", places=missing))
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
