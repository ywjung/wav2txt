"""파이프라인 단계 사이에 주고받는 데이터 구조."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Word:
    """받아쓰기 결과의 단어 하나 (시간 단위: 초)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Turn:
    """화자 분리 결과의 발화 구간 하나 (시간 단위: 초)."""

    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Utterance:
    """같은 화자가 이어서 말한 단어 묶음. 출력 TXT의 한 줄이 된다."""

    speaker: str
    start: float
    end: float
    text: str
    words: tuple[Word, ...] = field(default=(), compare=False)  # 테스트 UI의 단어 강조용
    # 이 발화 도중 함께 말한 다른 화자(화자 분리가 겹친 말로 찾은 경우). 그 사람 말은 받아쓰기에서 빠졌을 수 있다
    overlap: tuple[str, ...] = ()
