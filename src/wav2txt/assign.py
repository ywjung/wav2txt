"""단어에 화자를 배정하고, 같은 화자의 연속 단어를 한 발화로 묶는다."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from wav2txt.models import Turn, Utterance, Word

DEFAULT_SPEAKER = "SPEAKER_00"


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return min(a_end, b_end) - max(a_start, b_start)


def _distance(point: float, turn: Turn) -> float:
    if turn.start <= point <= turn.end:
        return 0.0
    return min(abs(point - turn.start), abs(point - turn.end))


def speaker_for(word: Word, turns: Sequence[Turn]) -> str:
    """단어와 시간이 가장 많이 겹치는 화자를 고른다.

    겹치는 구간이 없으면(화자 분리가 무음으로 본 곳) 단어 중앙과 가장 가까운 구간의 화자,
    화자 구간이 아예 없으면 DEFAULT_SPEAKER를 돌려준다.
    """
    if not turns:
        return DEFAULT_SPEAKER

    best = max(turns, key=lambda t: _overlap(word.start, word.end, t.start, t.end))
    if _overlap(word.start, word.end, best.start, best.end) > 0:
        return best.speaker

    middle = (word.start + word.end) / 2
    return min(turns, key=lambda t: _distance(middle, t)).speaker


def merge(words: Sequence[Word], turns: Sequence[Turn]) -> list[Utterance]:
    """단어마다 화자를 붙이고, 화자가 바뀔 때마다 새 발화를 시작한다."""
    utterances: list[Utterance] = []
    current: list[Word] = []
    current_speaker: str | None = None

    def flush() -> None:
        if current and current_speaker is not None:
            utterances.append(
                Utterance(
                    speaker=current_speaker,
                    start=current[0].start,
                    end=current[-1].end,
                    text=" ".join(w.text.strip() for w in current if w.text.strip()),
                    words=tuple(current),
                )
            )

    for word in sorted(words, key=lambda w: (w.start, w.end)):
        if not word.text.strip():
            continue
        speaker = speaker_for(word, turns)
        if speaker != current_speaker:
            flush()
            current = []
            current_speaker = speaker
        current.append(word)
    flush()
    return utterances


def speaker_name_map(
    utterances: Sequence[Utterance], turns: Sequence[Turn] = (), prefix: str = "화자"
) -> dict[str, str]:
    """SPEAKER_00 같은 라벨 → '화자1', '화자2' (처음 말한 순서).

    받아쓴 단어가 없는 화자(화자 분리에만 나온 화자)는 그 뒤 번호를 받는다.
    """
    names: dict[str, str] = {}
    for label in [u.speaker for u in utterances] + [t.speaker for t in sorted(turns, key=lambda t: t.start)]:
        if label not in names:
            names[label] = f"{prefix}{len(names) + 1}"
    return names


def rename_speakers(utterances: Sequence[Utterance], prefix: str = "화자") -> list[Utterance]:
    """SPEAKER_00 같은 라벨을 처음 말한 순서대로 '화자1', '화자2'로 바꾼다."""
    names = speaker_name_map(utterances, prefix=prefix)
    return [replace(u, speaker=names[u.speaker]) for u in utterances]
