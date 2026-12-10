"""발화 목록을 TXT 대본 문자열로 만든다."""

from __future__ import annotations

from collections.abc import Sequence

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
