"""단어에 화자를 배정하고, 같은 화자의 연속 단어를 한 발화로 묶는다."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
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
# 문장 가운데 앞뒤가 같은 화자인데 그 사이에 끼어든 다른 화자 조각(A-B-A). 이보다 짧고(초) 맞장구가 아니면 A로 바로잡는다.
# 전화 녹음처럼 목소리 구분이 어려운 녹음에서 '안녕하십니까 / 에스투비 / 홍길동입니다'처럼 한 문장이 쪼개지는 경우.
# 전화 음질로 바꾼 한국어 세트에서 단어 화자 정확도 99.1→99.6%, 96.5→97.5%. 원래 9세트는 그대로(EN2002a 97.7→97.8%) (claudedocs 31절)
MAX_INSIDE = 1.0
# 문장 끝에 떨어진 다른 화자 조각(A-B). 이보다 짧고(초), 앞부분보다 짧고, 맞장구가 아니면 A로 바로잡는다.
# 시험 9세트와 전화 음질 7세트의 틀린 단어 309 → 291개, 나빠진 세트 없음. 문장 앞 조각까지 고치면 나빠지는 세트가 있었다 (claudedocs 32절)
MAX_TAIL = 0.8
# 끼어든 조각이 이 말들로만 되어 있으면 실제 맞장구일 수 있어 그대로 둔다
BACKCHANNELS = frozenset(
    "네 네네 넵 예 예예 응 어 아 음 으음 어어 아아 그쵸 그죠 그렇죠 맞아요 맞습니다 알겠습니다 그렇구나 그래요 "
    "네네네 예예예 아하 그렇군요 그러시군요 그러네요 그렇네요 그러게요 맞네요 아니요 아뇨 여보세요 감사합니다 고맙습니다 "
    "yeah yes yep uh um mhm hmm okay ok right".split()
)
_STRIP = re.compile(r"[^\w]+")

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


class TurnIndex:
    """화자 구간을 시작 시각으로 정렬해 두고, 단어 근처의 구간만 살펴 화자를 고른다.

    단어마다 모든 구간을 훑으면 녹음 길이의 제곱으로 느려진다(3시간 회의에서 단어 3만 개 × 구간 3천 개).
    근처만 보아도 결과는 모든 구간을 훑을 때와 같다(같은 점수면 앞 구간을 고르는 것까지).
    """

    def __init__(self, turns: Sequence[Turn]) -> None:
        self.turns = list(turns)
        self.order = sorted(range(len(self.turns)), key=lambda i: self.turns[i].start)
        self.starts = [self.turns[i].start for i in self.order]
        self.longest = max((t.end - t.start for t in self.turns), default=0.0)

    def _starting_between(self, low: float, high: float) -> list[int]:
        """시작 시각이 [low, high]인 구간 번호(원래 순서)."""
        return sorted(self.order[bisect_left(self.starts, low) : bisect_right(self.starts, high)])

    def speaker_for(self, word: Word) -> str:
        if not self.turns:
            return DEFAULT_SPEAKER
        turns = self.turns
        # 단어와 겹치는 구간은 단어 끝 전에 시작하고, 가장 긴 구간 길이보다 앞에서 시작하지 않는다
        best, best_overlap = None, 0.0
        for i in self._starting_between(word.start - self.longest - 1e-6, word.end):
            overlap = _overlap(word.start, word.end, turns[i].start, turns[i].end)
            if overlap > best_overlap:
                best, best_overlap = i, overlap
        if best is not None:
            return turns[best].speaker

        middle = (word.start + word.end) / 2
        k = bisect_left(self.starts, middle)
        bound = min(_distance(middle, turns[self.order[j]]) for j in (k - 1, k) if 0 <= j < len(self.order))
        near = self._starting_between(middle - bound - self.longest - 1e-6, middle + bound + 1e-6)
        return turns[min(near, key=lambda i: _distance(middle, turns[i]))].speaker


def speaker_for(word: Word, turns: Sequence[Turn]) -> str:
    """단어와 시간이 가장 많이 겹치는 화자를 고른다.

    겹치는 구간이 없으면(화자 분리가 무음으로 본 곳) 단어 중앙과 가장 가까운 구간의 화자,
    화자 구간이 아예 없으면 DEFAULT_SPEAKER를 돌려준다. 단어가 많으면 TurnIndex를 한 번 만들어 쓴다.
    """
    return TurnIndex(turns).speaker_for(word)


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
    max_inside: float = MAX_INSIDE,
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
    길면 그대로 둔다. 문장 가운데 끼어든 조각은 fix_inside_fragments가 맡는다(맞장구는 남김).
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
    return fix_inside_fragments(words, result, groups, max_inside)


def is_backchannel(words: Sequence[Word]) -> bool:
    texts = [_STRIP.sub("", w.text).lower() for w in words]
    return all(not t or t in BACKCHANNELS for t in texts)


def fix_inside_fragments(
    words: Sequence[Word], speakers: Sequence[str], groups: Sequence[range], max_inside: float = MAX_INSIDE
) -> list[str]:
    """문장 가운데 A-B-A로 끼어든 짧은 B 조각이 맞장구('네', '예')가 아니면 A로 바꾼다.

    화자 분리가 한 사람의 문장 가운데 한두 단어를 다른 사람으로 보는 오류를 고친다. 실제 맞장구는
    대부분 짧은 대답말이라 남긴다. 문장 경계(문장부호, 쉼)를 넘는 조각은 대화 주고받기일 수 있어 건드리지 않는다.
    문장 안에 화자가 정확히 두 명일 때만 고친다.
    """
    result = list(speakers)
    for group in groups:
        if len({result[i] for i in group}) != 2:
            continue  # 셋 이상이 섞인 문장은 여러 사람이 겹쳐 주고받는 중일 수 있다(AMI 회의에서 잘못 고침)
        runs = _runs(result, group)
        for before, run, after in zip(runs, runs[1:], runs[2:]):
            a, b = result[before[0]], result[run[0]]
            if result[after[0]] != a or a == b:
                continue
            if words[run[-1]].end - words[run[0]].start > max_inside:
                continue
            fragment = [words[i] for i in run]
            if is_backchannel(fragment):
                continue
            for i in run:
                result[i] = a
    return result


def fix_sentence_tails(
    words: Sequence[Word], speakers: Sequence[str], pause: float = PHRASE_PAUSE, max_tail: float = MAX_TAIL
) -> list[str]:
    """한 문장이 A-B로 끝나고 B가 짧은 내용 단어면 A로 바꾼다 ('네, 맞습니다 | 선생님.' → 한 사람의 말).

    문장 안에 화자가 정확히 두 명이고 한 번만 바뀔 때만 고친다. B가 맞장구('네')거나 A보다 길면 그대로 둔다.
    """
    result = list(speakers)
    for group in phrases(words, pause):
        runs = _runs(result, group)
        if len(runs) != 2:
            continue
        head, tail = (words[r[-1]].end - words[r[0]].start for r in runs)
        if tail > max_tail or head < tail or is_backchannel([words[i] for i in runs[1]]):
            continue
        for i in runs[1]:
            result[i] = result[runs[0][0]]
    return result


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))  # pyannote는 목소리를 구하지 못한 화자를 0으로 채운다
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

    refine이 있으면 경계 보정 뒤에 단어별 화자를 한 번 더 고치고(목소리 특징으로 문장 다시 확인),
    마지막으로 문장 끝에 떨어진 짧은 조각을 정리한다.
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
    index = TurnIndex(turns)
    speakers = [index.speaker_for(w) for w in ordered]
    if smooth:
        speakers = smooth_speakers(ordered, speakers)
    if refine is not None and ordered:
        speakers = refine(ordered, speakers)
    if smooth:
        speakers = fix_sentence_tails(ordered, speakers)

    for word, speaker in zip(ordered, speakers):
        if speaker != current_speaker:
            flush()
            current = []
            current_speaker = speaker
        current.append(word)
    flush()
    return utterances


# 한 줄이 너무 길어지지 않게 나누는 기준 (split_long_utterances)
LINE_PAUSE = 5.0  # 같은 화자라도 이만큼(초) 말이 없으면 새 줄로 시작한다
LINE_SECONDS = 60.0  # 한 줄이 이보다 길어지면 그 전의 문장 끝에서 나눈다


def split_long_utterances(
    utterances: Sequence[Utterance], max_pause: float = LINE_PAUSE, max_seconds: float = LINE_SECONDS
) -> list[Utterance]:
    """한 사람이 오래 말한 발화를 여러 줄로 나눈다 (화자는 그대로).

    화자가 바뀔 때만 줄을 나누면, 혼자 3분 말한 부분이 시각 하나에 1,500자짜리 한 줄이 되고, 1분 쉬었다 이은 말도
    쉬지 않고 말한 것처럼 적힌다. 긴 쉼에서는 바로 나누고, max_seconds를 넘으면 마지막 문장 끝(없으면 마지막 쉼)에서 나눈다.
    나눌 곳이 없으면(쉼도 문장부호도 없는 말) 나올 때까지 잇는다.
    """
    out: list[Utterance] = []
    for u in utterances:
        words = u.words
        cuts: list[int] = []
        start = 0
        sentence = breath = 0  # 지금 줄에서 나눌 수 있는 마지막 자리 (0이면 없음)
        for i in range(1, len(words)):
            gap = words[i].start - words[i - 1].end
            if gap >= max_pause:
                cuts.append(i)
                start, sentence, breath = i, 0, 0
                continue
            if SENTENCE_END.search(words[i - 1].text.strip()):
                sentence = i
            elif gap >= PHRASE_PAUSE:
                breath = i
            if words[i].end - words[start].start > max_seconds and (cut := sentence or breath):
                cuts.append(cut)
                start, sentence, breath = cut, 0, breath if breath > cut else 0
        if not cuts:
            out.append(u)
            continue
        for a, b in zip([0, *cuts], [*cuts, len(words)]):
            part = words[a:b]
            text = " ".join(w.text.strip() for w in part if w.text.strip())
            out.append(replace(u, start=part[0].start, end=part[-1].end, text=text, words=part))
    return out


def drop_trailing_commas(utterances: Sequence[Utterance]) -> list[Utterance]:
    """줄 끝의 쉼표를 뗀다. 받아쓰기는 말이 이어진다고 보고 '네,'처럼 쉼표를 찍는데, 화자가 바뀌어 줄이 끝나면 어색하다."""
    fixed: list[Utterance] = []
    for u in utterances:
        text = u.text.rstrip()
        if not text.endswith((",", "，", "、")):
            fixed.append(u)
            continue
        words = u.words
        if words and words[-1].text.rstrip().endswith((",", "，", "、")):
            last = words[-1]
            words = (*words[:-1], replace(last, text=last.text.rstrip()[:-1]))
        fixed.append(replace(u, text=text[:-1], words=words))
    return fixed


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


# 겹친 말 표시 (mark_overlaps): 다른 화자가 발화 도중 이만큼(초) 이상 함께 말했다고 화자 분리가 판단하면 표시한다
OVERLAP_MIN_SECONDS = 1.0


def overlap_regions(speech: Sequence[Turn]) -> list[Turn]:
    """화자 구간(겹침 포함)에서 두 명 이상이 함께 말하는 부분만 화자별로 잘라 돌려준다.

    결과의 Turn은 '이 화자가 다른 누군가와 함께 말한 구간'이다. 같은 화자의 맞닿은 조각은 잇는다.
    """
    events: list[tuple[float, int, str]] = []
    for t in speech:
        if t.end > t.start:
            events += [(t.start, 1, t.speaker), (t.end, -1, t.speaker)]
    events.sort(key=lambda e: (e[0], e[1]))
    active: dict[str, int] = {}
    pieces: dict[str, list[list[float]]] = {}
    previous = None
    for time, delta, speaker in events:
        if previous is not None and time > previous:
            current = [s for s, n in active.items() if n > 0]
            if len(current) >= 2:
                for s in current:
                    runs = pieces.setdefault(s, [])
                    if runs and runs[-1][1] >= previous - 1e-9:
                        runs[-1][1] = time
                    else:
                        runs.append([previous, time])
        active[speaker] = active.get(speaker, 0) + delta
        previous = time
    return sorted((Turn(a, b, s) for s, runs in pieces.items() for a, b in runs), key=lambda t: (t.start, t.speaker))


def mark_overlaps(
    utterances: Sequence[Utterance], regions: Sequence[Turn], min_seconds: float = OVERLAP_MIN_SECONDS
) -> list[Utterance]:
    """발화마다, 그 발화 시간 안에서 다른 화자가 함께 말한 시간이 min_seconds초 이상이면 그 화자를 overlap에 적는다.

    받아쓰기는 섞인 소리에서 주로 큰 목소리 한 사람의 말만 적으므로, 함께 말한 사람의 말은 대본에서 빠졌을 수 있다.
    그 사람 말이 따로 받아써져 자기 발화가 되었다면 그 시간은 이 발화 밖에 있어 세지 않는다.
    """
    if not regions:
        return list(utterances)
    ordered = sorted(regions, key=lambda t: t.start)
    starts = [t.start for t in ordered]
    longest = max(t.end - t.start for t in ordered)
    out: list[Utterance] = []
    for u in utterances:
        seconds: dict[str, float] = {}
        for t in ordered[bisect_left(starts, u.start - longest) : bisect_right(starts, u.end)]:
            if t.speaker == u.speaker:
                continue
            shared = _overlap(u.start, u.end, t.start, t.end)
            if shared > 0:
                seconds[t.speaker] = seconds.get(t.speaker, 0.0) + shared
        others = tuple(s for s, v in seconds.items() if v >= min_seconds)  # 먼저 겹친 화자부터
        out.append(replace(u, overlap=others) if others else u)
    return out
