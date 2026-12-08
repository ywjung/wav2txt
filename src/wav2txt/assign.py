"""단어에 화자를 배정하고, 같은 화자의 연속 단어를 한 발화로 묶는다."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from wav2txt.models import Turn, Utterance, Word

DEFAULT_SPEAKER = "SPEAKER_00"

# 한 문장 안의 짧은 화자 조각을 문장의 주 화자로 바로잡을 때 쓰는 기준 (smooth_speakers)
SENTENCE_END = re.compile(r"[.?!。？！…][\"'”’)\]]*$")
PHRASE_PAUSE = 0.5  # 단어 사이가 이만큼(초) 비면 문장부호가 없어도 다른 문장으로 본다
MAX_FRAGMENT = 2.0  # 이보다 짧은(초) 다른 화자 조각만 바로잡는다. 긴 조각은 실제 화자 전환으로 둔다
BOUNDARY_GAP = 0.3  # 화자가 바뀌는 쪽에 이만큼(초) 쉼이 있을 때만 바로잡는다. 쉼 없이 이어 말하면 실제 전환일 수 있다

# 문장 전체를 목소리 특징으로 다시 확인할 때 쓰는 기준 (reassign_sentences)
# 공개 시험 녹음 5세트에서 고친 단어가 망친 단어보다 많고 망친 단어가 0인 범위의 보수적인 쪽 (claudedocs 15절)
REASSIGN_MIN_DURATION = 1.0  # 이보다 짧은(초) 문장은 목소리 특징이 불안정해 건드리지 않는다
REASSIGN_MARGIN = 0.2  # 다른 화자가 이만큼(코사인 거리) 이상 더 가까울 때만 바꾼다

# [(시작초, 끝초), ...] → 구간마다 목소리 특징(못 구하면 None). 한 번에 넘겨 GPU에서 묶어 계산하게 한다
Embedder = Callable[[Sequence[tuple[float, float]]], "list[np.ndarray | None]"]
Refiner = Callable[[Sequence[Word], list[str]], list[str]]  # (시간순 단어, 단어별 화자) → 고친 단어별 화자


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


def phrases(words: Sequence[Word], pause: float = PHRASE_PAUSE) -> list[range]:
    """시간순 단어를 문장 단위로 나눈다: 문장부호로 끝나는 단어 뒤, 또는 pause초 이상 빈 곳에서 끊는다."""
    groups: list[range] = []
    start = 0
    for i, word in enumerate(words):
        last = i == len(words) - 1
        if last or SENTENCE_END.search(word.text.strip()) or words[i + 1].start - word.end >= pause:
            groups.append(range(start, i + 1))
            start = i + 1
    return groups


def _runs(speakers: Sequence[str], group: range) -> list[range]:
    """group 안에서 같은 화자가 이어지는 구간들."""
    runs: list[range] = []
    begin = group.start
    for i in group:
        if i == group.stop - 1 or speakers[i + 1] != speakers[i]:
            runs.append(range(begin, i + 1))
            begin = i + 1
    return runs


def smooth_speakers(
    words: Sequence[Word],
    speakers: Sequence[str],
    pause: float = PHRASE_PAUSE,
    max_fragment: float = MAX_FRAGMENT,
    boundary_gap: float = BOUNDARY_GAP,
) -> list[str]:
    """화자가 바뀌는 경계에서 문장 머리·꼬리에 잘못 붙은 짧은 화자 조각을 바로잡는다.

    화자 분리 모델은 새 화자가 쉼 뒤에 말을 시작하면 처음 0.5~1초를 앞 화자로, 말끝을 다음 화자로
    붙이는 경향이 있다. 받아쓰기는 문장 경계(문장부호, 쉼)를 잘 잡으므로 이 모양만 골라 고친다.

    - 문장 머리 조각: 앞 문장 뒤에 쉼(boundary_gap초 이상)이 있고, 앞 문장의 화자와 같고,
      문장의 주 화자와 다르면 → 주 화자
    - 문장 꼬리 조각: 다음 문장 앞에 쉼이 있고, 다음 문장의 화자와 같고, 주 화자와 다르면 → 주 화자

    쉼 조건은 실제 대화에서 쉼 없이 말을 이어받거나(맞장구, 말 끝맺어 주기) 같은 사람이 곧바로 다음
    문장을 잇는 경우를 건드리지 않기 위한 것이다. 경계 오차는 주로 쉼을 사이에 두고 화자가 바뀔 때 생긴다.

    주 화자는 문장 안 단어 시간의 과반을 차지한 화자다. 과반인 화자가 없거나, 조각이 max_fragment초보다
    길거나, 조각이 문장 가운데에 있으면(실제 맞장구·끼어들기일 수 있음) 그대로 둔다.
    """
    result = list(speakers)
    groups = phrases(words, pause)
    for n, group in enumerate(groups):
        runs = _runs(speakers, group)
        if len(runs) < 2:
            continue
        share: dict[str, float] = {}
        for i in group:
            share[speakers[i]] = share.get(speakers[i], 0.0) + max(words[i].end - words[i].start, 0.0)
        dominant = max(share, key=share.__getitem__)
        if share[dominant] <= sum(share.values()) / 2:
            continue

        def short(run: range) -> bool:
            return words[run[-1]].end - words[run[0]].start <= max_fragment

        head, tail = runs[0], runs[-1]
        before = after = None
        if n > 0 and words[group.start].start - words[group.start - 1].end >= boundary_gap:
            before = speakers[group.start - 1]
        if n < len(groups) - 1 and words[group.stop].start - words[group.stop - 1].end >= boundary_gap:
            after = speakers[group.stop]
        if speakers[head[0]] != dominant and speakers[head[0]] == before and short(head):
            for i in head:
                result[i] = dominant
        if speakers[tail[0]] != dominant and speakers[tail[0]] == after and short(tail):
            for i in tail:
                result[i] = dominant
    return result


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 1.0 - float(np.dot(a, b)) / denom if denom > 0 else 1.0


def reassign_sentences(
    words: Sequence[Word],
    speakers: Sequence[str],
    embed: Embedder,
    centroids: Mapping[str, np.ndarray],
    pause: float = PHRASE_PAUSE,
    min_duration: float = REASSIGN_MIN_DURATION,
    margin: float = REASSIGN_MARGIN,
) -> list[str]:
    """문장마다 목소리 특징을 화자별 평균 목소리(centroids)와 비교해, 문장을 통째로 잘못 본 화자를 바로잡는다.

    경계 보정(smooth_speakers)은 문장 머리·꼬리의 짧은 조각만 고치므로, 화자 분리가 문장 하나를
    통째로(또는 대부분을) 다른 화자로 본 경우는 남는다. 이 함수가 그 경우를 맡는다.

    - min_duration초보다 짧은 문장, 목소리 특징을 못 구한 문장은 그대로 둔다.
    - 가장 가까운 화자가 지금 화자(문장 안 단어 수가 가장 많은 화자)보다 margin 이상 가까울 때만 바꾼다.
    - 문장 안에 화자가 여럿이면, 이미 그 문장에 있는 화자로만 합친다. 여러 사람이 겹쳐 말한 구간의 특징은
      섞여서 엉뚱한 제3의 화자에 가깝게 나오기 때문이다.
    """
    result = list(speakers)
    if not centroids:
        return result
    candidates = []
    for group in phrases(words, pause):
        start, end = words[group[0]].start, words[group[-1]].end
        present = [result[i] for i in group]
        current = max(dict.fromkeys(present), key=present.count)
        if end - start >= min_duration and current in centroids:
            candidates.append((group, present, current, (start, end)))
    if not candidates:
        return result
    vectors = embed([span for *_, span in candidates])
    for (group, present, current, _), vector in zip(candidates, vectors):
        if vector is None:
            continue
        distance = {spk: _cosine_distance(vector, c) for spk, c in centroids.items()}
        best = min(distance, key=distance.__getitem__)
        if best == current or distance[current] - distance[best] < margin:
            continue
        if len(set(present)) > 1 and best not in present:
            continue
        for i in group:
            result[i] = best
    return result


def merge(
    words: Sequence[Word], turns: Sequence[Turn], smooth: bool = True, refine: Refiner | None = None
) -> list[Utterance]:
    """단어마다 화자를 붙이고(문장 안의 짧은 화자 조각은 바로잡음), 화자가 바뀔 때마다 새 발화를 시작한다.

    refine이 있으면 경계 보정 뒤에 단어별 화자를 한 번 더 고친다(목소리 특징으로 문장 다시 확인).
    """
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

    ordered = [w for w in sorted(words, key=lambda w: (w.start, w.end)) if w.text.strip()]
    speakers = [speaker_for(w, turns) for w in ordered]
    if smooth:
        speakers = smooth_speakers(ordered, speakers)
    if refine is not None and ordered:
        speakers = refine(ordered, speakers)

    for word, speaker in zip(ordered, speakers):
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
