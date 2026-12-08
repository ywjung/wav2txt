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
