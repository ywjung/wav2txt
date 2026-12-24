"""발화 목록을 TXT 대본 문자열로 만든다."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from wav2txt.models import Utterance


def format_time(seconds: float) -> str:
    """초를 HH:MM:SS로 바꾼다 (소수점 아래는 버림)."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def overlap_note(speakers: Sequence[str]) -> str:
    """함께 말한 화자 표시. 화면(index.html)도 같은 모양을 쓴다."""
    return f" (동시 발화: {', '.join(speakers)})" if speakers else ""


def render_txt(utterances: Sequence[Utterance]) -> str:
    """'[HH:MM:SS - HH:MM:SS] 화자N: 텍스트' 형식의 줄로 만든다. 발화가 없으면 빈 문자열.

    다른 화자가 함께 말한 발화는 줄 끝에 ' (동시 발화: 화자2)'를 붙인다.
    """
    lines = [
        f"[{format_time(u.start)} - {format_time(u.end)}] {u.speaker}: {u.text}{overlap_note(u.overlap)}"
        for u in utterances
    ]
    return "\n".join(lines) + "\n" if lines else ""


def name_speakers(utterances: Sequence[Utterance], names: Sequence[str]) -> list[Utterance]:
    """'화자1', '화자2'…를 처음 말한 순서대로 names로 바꾼다 (예: 상담 통화 → 상담원, 고객). 남는 화자는 그대로.

    서로 다른 화자에게 같은 이름을 주었으면 이어지는 줄을 한 줄로 합친다(테스트 UI의 이름 바꾸기와 같음).
    한 화자의 긴 말을 나눠 둔 줄(split_long_utterances)은 다시 합치지 않는다.
    """
    mapping = {f"화자{i}": name for i, name in enumerate(names, 1) if name}  # 빈 이름은 화자N 그대로
    out: list[Utterance] = []
    previous = None  # 바로 앞 줄의 원래 화자
    for u in utterances:
        speaker = mapping.get(u.speaker, u.speaker)
        overlap = tuple(dict.fromkeys(o for o in (mapping.get(s, s) for s in u.overlap) if o != speaker))
        renamed = replace(u, speaker=speaker, overlap=overlap)
        last = out[-1] if out else None
        joined, previous = u.speaker != previous, u.speaker
        if last is not None and last.speaker == speaker and joined:
            out[-1] = replace(
                last,
                end=u.end,
                text=f"{last.text} {u.text}",
                words=last.words + u.words,
                overlap=tuple(dict.fromkeys(last.overlap + overlap)),
            )
        else:
            out.append(renamed)
    return out
