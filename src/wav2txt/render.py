"""발화 목록을 TXT 대본 문자열로 만들고, 그렇게 만든 대본에서 화자 이름과 한 말을 가려낸다."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace

from wav2txt.models import Utterance

_LINE_TIME = re.compile(r"^\[\d+:\d\d:\d\d - \d+:\d\d:\d\d\] ", re.M)
_SPEAKER = re.compile(_LINE_TIME.pattern + r"([^:\n]+): ", re.M)
_SPOKEN = re.compile(_SPEAKER.pattern + r"(.*)$", re.M)
_OVERLAP = re.compile(r" \(동시 발화: ([^)\n]+)\)$", re.M)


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


def strip_times(transcript: str) -> str:
    """줄 앞의 시각을 뺀다."""
    return _LINE_TIME.sub("", transcript)


def strip_labels(transcript: str) -> str:
    """시각, 화자 이름, 동시 발화 표시를 빼고 한 말만 남긴다."""
    return _OVERLAP.sub("", strip_times(_SPEAKER.sub("", transcript)))


def spoken_lines(transcript: str) -> list[tuple[str, str]]:
    """대본의 (화자 이름, 한 말)들. render_txt()의 형식이 아닌 줄은 뺀다."""
    return _SPOKEN.findall(_OVERLAP.sub("", transcript))


def speaker_names(transcript: str) -> list[str]:
    """대본에 나오는 화자 이름들(겹쳐서만 말한 사람 포함). render_txt()의 형식이 아니면 빈 목록."""
    names = _SPEAKER.findall(transcript)
    overlapping = [name for note in _OVERLAP.findall(transcript) for name in note.split(", ")] if names else []
    return list(dict.fromkeys(names + overlapping))


def name_speakers(utterances: Sequence[Utterance], names: Sequence[str]) -> list[Utterance]:
    """'화자1', '화자2'…를 처음 말한 순서대로 names로 바꾼다 (예: 상담 통화 → 상담원, 고객). 남는 화자는 그대로."""
    return replace_names(utterances, {f"화자{i}": name for i, name in enumerate(names, 1) if name})  # 빈 이름은 화자N 그대로


def replace_names(utterances: Sequence[Utterance], mapping: Mapping[str, str]) -> list[Utterance]:
    """화자 이름을 mapping대로 바꾼다. mapping에 없는 화자는 그대로.

    서로 다른 화자에게 같은 이름을 주었으면 이어지는 줄을 한 줄로 합친다(테스트 UI의 이름 바꾸기와 같음).
    한 화자의 긴 말을 나눠 둔 줄(split_long_utterances)은 다시 합치지 않는다.
    """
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
