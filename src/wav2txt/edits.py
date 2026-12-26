"""사용자가 고친 줄을 대본에 입힌다: 화자 바꾸기, 글자 고치기, 한 줄을 여러 사람의 말로 나누기, 지우기.

받아쓴 대본은 그대로 두고 고친 것만 줄 번호로 적어 둔다. 그래서 용어 사전을 켜고 꺼도 고친 줄이 남고, 언제든 되돌릴 수 있다.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from wav2txt.models import Utterance, Word

MAX_PARTS = 50  # 한 줄을 나눌 수 있는 최대 개수
_NEW_SPEAKER = re.compile(r"화자[1-9]\d?")


@dataclass(frozen=True)
class Part:
    """고친 줄의 한 조각. 나누지 않았으면 한 줄에 하나다."""

    speaker: str
    text: str | None = None  # None이면 받아쓴 글자를 그대로 둔다(용어 사전도 따른다). 빈 글자면 지운 줄이다


def read_parts(value: Any, speakers: Collection[str]) -> tuple[Part, ...] | None:
    """화면이 보낸 조각들을 읽는다. None은 원래대로 되돌리라는 뜻이다. speakers는 이 대본에 있는 화자들."""
    if value is None:
        return None
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_PARTS or not all(isinstance(p, dict) for p in value):
        raise ValueError("고친 줄의 형식이 틀렸습니다")
    parts = []
    for p in value:
        speaker, text = p.get("speaker"), p.get("text")
        if not isinstance(speaker, str) or not (speaker in speakers or _NEW_SPEAKER.fullmatch(speaker)):
            raise ValueError("없는 화자입니다")
        if not isinstance(text, str) and (text is not None or len(value) > 1):
            raise ValueError("고친 줄의 형식이 틀렸습니다")
        parts.append(Part(speaker, None if text is None else " ".join(text.split())))
    return tuple(p for p in parts if p.text != "") or (parts[0],)


def edit_line(u: Utterance, parts: Sequence[Part]) -> list[Utterance]:
    """발화 하나를 고친 조각들로 바꾼다. 그대로 둔 단어는 제 시간을 지키고, 고친 단어는 그 자리의 시간을 나눠 갖는다."""
    own = {p.speaker for p in parts}
    base = replace(u, overlap=tuple(s for s in u.overlap if s not in own))  # 이제 따로 적힌 사람은 함께 말했다고 적지 않는다
    if parts[0].text is None:
        return [replace(base, speaker=parts[0].speaker)]
    texts = [(p.text or "").split() for p in parts]
    words = iter(_timed([t for tokens in texts for t in tokens], u))
    out = []
    for part, tokens in zip(parts, texts):
        mine = tuple(next(words) for _ in tokens)
        start, end = (mine[0].start, mine[-1].end) if mine else (u.start, u.end)
        out.append(replace(base, speaker=part.speaker, start=start, end=end, text=" ".join(tokens), words=mine))
    return out


def _timed(tokens: list[str], u: Utterance) -> list[Word]:
    old = u.words or (Word(u.text, u.start, u.end),)
    out: list[Word] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, [_key(w.text) for w in old], [_key(t) for t in tokens], autojunk=False).get_opcodes():
        if tag == "equal" or i2 - i1 == j2 - j1:  # 단어 수가 같으면 하나씩 짝짓는다
            out += [Word(t, w.start, w.end) for t, w in zip(tokens[j1:j2], old[i1:i2])]
        elif tag == "replace":
            out += _spread(tokens[j1:j2], old[i1].start, old[i2 - 1].end)
        elif tag == "insert":  # 새로 적은 단어는 앞뒤 단어 사이의 빈 시간에 둔다
            before = old[i1 - 1].end if i1 else u.start
            out += _spread(tokens[j1:j2], before, max(before, old[i1].start if i1 < len(old) else u.end))
    return out


def _key(word: str) -> str:
    """단어를 견줄 때 쓰는 모양. 쉼표나 마침표만 고쳤으면 같은 단어다."""
    return re.sub(r"[^\w]", "", word) or word.strip()


def _spread(tokens: Sequence[str], start: float, end: float) -> list[Word]:
    """시간을 글자 수대로 나눈다."""
    total, done, out = sum(map(len, tokens)), 0, []
    for t in tokens:
        first, done = done, done + len(t)
        out.append(Word(t, start + (end - start) * first / total, start + (end - start) * done / total))
    return out
