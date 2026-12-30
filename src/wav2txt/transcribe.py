"""Cohere Transcribe 2.0으로 받아쓰고 단어별 시간을 구한다 (로컬 모델 폴더 전용)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Word
from wav2txt.runtime import is_out_of_memory, release_cache

# 긴 오디오는 이 길이(초)씩 나눠 받아쓴다. processor는 오디오를 35초 조각으로 나눈 뒤 모든 조각을 한 번에
# 모델에 넣으므로, 통째로 넣으면 메모리가 길이에 비례해 커진다(M4 Max 측정, 60분 녹음: GPU 24.5GB).
# 10분씩 넣으면 길이와 관계없이 GPU 최대 약 8.8GB(모델만 5.1GB)로, 화자 분리 단계의 최대(약 10.4GB)보다 작다.
# 5분으로 줄이면 7.0GB지만 10% 정도 느려진다.
WINDOW_SECONDS = 600.0
SPLIT_SEARCH_SECONDS = 10.0  # 경계 직전 이 구간에서 가장 조용한 곳을 골라 자른다(말 중간을 자르지 않도록)
# 나눈 구간은 앞뒤로 이만큼(초) 더 넣어 받아쓰고, 겹친 부분에서 두 구간 모두 단어가 없는 지점을 골라 잇는다.
# 겹치지 않고 자르면 경계에서 짧은 말이 빠지고("Yep.") 문장이 끝난 것처럼 마침표가 붙었다("주총과. 금융기관").
# 시험 회의 녹음의 경계 18곳에서 빠졌던 말 2곳이 돌아오고 끼어든 마침표 5곳이 사라졌다. 처리 시간은 약 4% 늘어난다 (claudedocs 30절).
WINDOW_OVERLAP_SECONDS = 15.0
_JOIN_STEP = 0.02  # 잇는 지점을 찾는 간격(초)
# GPU 메모리가 모자라 구간을 받아쓰지 못하면 구간을 반씩 줄여 다시 받아쓴다. 이보다 짧게는 줄이지 않는다
# (앞뒤로 겹쳐 받는 15초씩에 비해 구간이 너무 짧아지면 같은 소리를 여러 번 받아쓰게 된다)
MIN_WINDOW_SECONDS = 60.0
# 짧은 조각은 이만큼씩 묶어 한꺼번에 받아쓴다. 앞뒤를 자른 자신 없는 곳 86개로 재니 하나씩 넣을 때 20.0초가 6.3초로 줄고
# 85개의 결과가 같았다 (M4 Max)
CLIPS_AT_ONCE = 8
MAX_CLIP_SECONDS = 30.0  # 이보다 긴 조각은 따로 받아쓴다. processor가 35초에서 나누어 함께 넣은 만큼 메모리를 더 쓴다
_QUIET_FRAME = int(0.1 * SAMPLE_RATE)

WindowProgress = Callable[[int, int], None]


def split_points(audio: np.ndarray, window: float = WINDOW_SECONDS, search: float = SPLIT_SEARCH_SECONDS) -> list[int]:
    """오디오를 window초 안팎의 구간으로 나눌 샘플 위치(시작 0, 끝 len 포함)를 돌려준다.

    각 경계는 목표 지점 앞 search초 안에서 0.1초 평균 에너지가 가장 낮은 곳이다.
    """
    total = len(audio)
    size = int(window * SAMPLE_RATE)
    if total <= size:
        return [0, total]
    points = [0]
    while total - points[-1] > size:
        target = points[-1] + size
        lo = max(points[-1] + 1, target - int(search * SAMPLE_RATE))
        frames = (target - lo) // _QUIET_FRAME
        if frames < 1:
            cut = target
        else:
            region = audio[lo : lo + frames * _QUIET_FRAME].astype(np.float32).reshape(frames, _QUIET_FRAME)
            cut = lo + int(np.argmin(np.mean(region * region, axis=1))) * _QUIET_FRAME + _QUIET_FRAME // 2
        points.append(cut)
    points.append(total)
    return points


def join_point(before: list[Word], after: list[Word], cut: float, reach: float) -> float:
    """앞 구간 단어(before)와 뒤 구간 단어(after)를 이을 시각을 cut ± reach초 안에서 고른다.

    두 구간 모두 그 시각에 걸친 단어가 없고(한 단어가 양쪽에 들어가거나 빠지지 않게), 가장 가까운 단어 끝과
    가장 멀리 떨어진 곳을 고른다. 같으면 cut에 가까운 곳. 그런 곳이 없으면(쉼 없이 이어진 말) cut을 쓴다.
    """
    # 범위 끝 바로 바깥의 단어까지 넣어야 범위 끝이 단어와 붙어 있는지 안다
    near = [w for w in (*before, *after) if w.end > cut - 2 * reach and w.start < cut + 2 * reach]
    if not near:
        return cut
    starts = np.array([w.start for w in near])
    ends = np.array([w.end for w in near])
    edges = np.concatenate([starts, ends])
    times = cut + np.arange(-reach, reach + _JOIN_STEP / 2, _JOIN_STEP)
    inside = (starts[None, :] < times[:, None]) & (times[:, None] < ends[None, :])
    free = ~inside.any(axis=1)
    if not free.any():
        return cut
    clearance = np.where(free, np.abs(times[:, None] - edges[None, :]).min(axis=1), -1.0)
    best = np.flatnonzero(clearance == clearance.max())
    return float(times[best[np.argmin(np.abs(times[best] - cut))]])


def join_windows(pieces: list[list[Word]], cuts: list[float], reach: float) -> list[Word]:
    """겹쳐 받아쓴 구간들의 단어(원래 시간 기준)를 이어 붙인다. cuts[i]는 i번째와 i+1번째 구간을 나눈 시각."""
    if len(pieces) == 1:
        return list(pieces[0])
    joins = [join_point(pieces[i], pieces[i + 1], cut, reach) for i, cut in enumerate(cuts)]
    bounds = [float("-inf"), *joins, float("inf")]
    return [
        w for i, part in enumerate(pieces) for w in part if bounds[i] <= (w.start + w.end) / 2 < bounds[i + 1]
    ]


def word_confidences(pieces: Sequence[str], scores: Sequence[float], text: str) -> list[tuple[str, float | None]]:
    """text의 단어마다 (단어, 확신도). 확신도는 그 단어를 이룬 토막(▁로 시작하면 새 단어)의 확률 중 가장 낮은 것이다.

    토막과 단어의 수가 맞지 않으면(띄어 쓰지 않는 언어 등) 어느 단어의 것인지 알 수 없으므로 모두 None으로 둔다.
    """
    lowest: list[float] = []
    inside = False  # 지금 단어에 글자가 들어왔는가. 홀로 온 ▁는 뒤 단어의 것이다
    for piece, score in zip(pieces, scores):
        if not lowest or (piece.startswith("▁") and inside):
            lowest.append(1.0)
            inside = False
        lowest[-1] = min(lowest[-1], score)
        inside = inside or bool(piece.strip("▁"))
    words = text.split()
    return list(zip(words, lowest)) if len(words) == len(lowest) else [(w, None) for w in words]


def with_confidence(words: Iterable[Word], known: Iterable[tuple[str, float | None]]) -> list[Word]:
    """시간을 잰 단어에 확신도를 붙인다. known에는 시간을 재지 않은 단어(문장부호만 있는 말)도 들어 있다."""
    known = list(known)
    out, at = [], 0
    for w in words:
        found = next((i for i in range(at, len(known)) if known[i][0] == w.text), None)
        if found is not None:
            w, at = replace(w, confidence=known[found][1]), found + 1
        out.append(w)
    return out


def _words(result: dict[str, Any]) -> list[Word]:
    return [Word(text=c["text"], start=float(c["timestamp"][0]), end=float(c["timestamp"][1])) for c in result["chunks"]]


class Transcriber:
    def __init__(self, model_path: Path, device: torch.device, dtype: torch.dtype) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()  # 'Loading weights' 막대가 진행 로그와 섞이지 않게
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_path, dtype=dtype, local_files_only=True
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = "ko",
        transcript_mode: str = "verbatim",
        progress: WindowProgress | None = None,
        window: float | None = WINDOW_SECONDS,
    ) -> tuple[str, list[Word]]:
        """16kHz mono 배열을 받아 (전체 텍스트, 단어 목록)을 돌려준다.

        window초보다 길면 조용한 지점에서 나눠, 앞뒤로 WINDOW_OVERLAP_SECONDS초씩 더 넣어 차례로 받아쓰고
        단어 시간을 원래 위치로 옮긴 뒤 겹친 부분에서 이어 붙인다(join_windows).
        progress(완료한 구간 수, 전체 구간 수)로 진행 상황을 알린다. window=None이면 통째로 넣는다.
        """
        points = split_points(audio, window) if window else [0, len(audio)]
        total = len(points) - 1
        if total == 1:
            if progress:
                progress(0, 1)
            text, words = self._window(audio, language, transcript_mode, window)
            if progress:
                progress(1, 1)
            return text.strip(), words
        extra = int(WINDOW_OVERLAP_SECONDS * SAMPLE_RATE)
        pieces: list[list[Word]] = []
        for i, (start, end) in enumerate(zip(points, points[1:])):
            if progress:
                progress(i, total)
            lo, hi = max(0, start - extra), min(len(audio), end + extra)
            _, part = self._window(audio[lo:hi], language, transcript_mode, window)
            offset = lo / SAMPLE_RATE
            pieces.append([replace(w, start=w.start + offset, end=w.end + offset) for w in part])
            release_cache(self.model.device)  # 다음 구간·화자 분리가 쓸 수 있게 GPU 캐시를 돌려준다
        if progress:
            progress(total, total)
        # 잇는 지점은 원래 경계 ± 겹친 길이의 절반 안에서 고른다 (양쪽 구간 모두 앞뒤 문맥이 있는 곳)
        words = join_windows(pieces, [p / SAMPLE_RATE for p in points[1:-1]], WINDOW_OVERLAP_SECONDS / 2)
        return " ".join(w.text.strip() for w in words if w.text.strip()), words

    def transcribe_clips(
        self, clips: Sequence[np.ndarray], language: str | None = "ko", transcript_mode: str = "verbatim"
    ) -> list[list[Word]]:
        """짧은 조각 여럿의 단어 목록을 준 순서대로 돌려준다(시간은 조각 시작 기준, 확신도는 재지 않는다)."""
        found: list[list[Word]] = [[] for _ in clips]
        short = []
        for i, clip in enumerate(clips):
            if len(clip) > MAX_CLIP_SECONDS * SAMPLE_RATE:
                _, found[i] = self.transcribe(clip, language, transcript_mode)
            elif len(clip):
                short.append(i)
        short.sort(key=lambda i: len(clips[i]))  # 길이가 비슷한 것끼리 묶어야 짧은 조각에 붙는 빈 소리가 적다
        size = CLIPS_AT_ONCE
        while short:
            group = short[:size]
            try:
                heard = self._transcribe_together([clips[i] for i in group], language, transcript_mode)
            except Exception as err:
                if not is_out_of_memory(err) or len(group) == 1:
                    raise
                heard = None
            if heard is None:  # _window처럼 except를 벗어난 뒤에 메모리를 돌려준다
                release_cache(self.model.device)
                size = len(group) // 2
                continue
            for i, words in zip(group, heard):
                found[i] = words
            short = short[len(group) :]
        release_cache(self.model.device)
        return found

    def _window(
        self, audio: np.ndarray, language: str | None, transcript_mode: str, window: float | None
    ) -> tuple[str, list[Word]]:
        """한 구간을 받아쓴다. GPU 메모리가 모자라면 구간을 반으로 줄여 나눠 받아쓴다 (MIN_WINDOW_SECONDS까지)."""
        try:
            return self._transcribe_window(audio, language, transcript_mode)
        except Exception as err:
            smaller = min(window or float("inf"), len(audio) / SAMPLE_RATE) / 2
            if not is_out_of_memory(err) or smaller < MIN_WINDOW_SECONDS:
                raise
        # except를 벗어나 오류가 붙들던 텐서가 풀린 뒤에 돌려줘야 메모리가 실제로 빈다 (안에서 다시 하면 1GB 넘게 잡힌 채였다)
        release_cache(self.model.device)
        return self.transcribe(audio, language, transcript_mode, window=smaller)

    def _transcribe_window(
        self, audio: np.ndarray, language: str | None, transcript_mode: str
    ) -> tuple[str, list[Word]]:
        """35초가 넘는 오디오는 processor가 조용한 지점에서 나누고(audio_chunk_index),
        align_word_timestamps가 조각별 시간을 원래 오디오 기준으로 되돌려 합친다.
        """
        (result,), outputs, row_texts = self._generate(audio, language, transcript_mode, output_logits=True)
        return result["text"], with_confidence(_words(result), self._confidences(outputs, row_texts))

    @torch.inference_mode()
    def _transcribe_together(
        self, clips: list[np.ndarray], language: str | None, transcript_mode: str
    ) -> list[list[Word]]:
        results, _, _ = self._generate(clips, language, transcript_mode)
        return [_words(result) for result in results]

    def _generate(
        self, audio: np.ndarray | list[np.ndarray], language: str | None, transcript_mode: str, **more: Any
    ) -> tuple[list[dict[str, Any]], Any, list[str]]:
        """(소리마다 시간을 잰 글, 모델의 답, 조각마다의 글)."""
        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=transcript_mode
        ).to(self.model.device, dtype=self.model.dtype)
        outputs = self.model.generate(**inputs, return_alignment_logits=True, **more)

        # 조각(행)마다 텍스트를 따로 디코딩해야 조각별 alignment logits와 짝이 맞는다
        row_texts = self.processor.decode(outputs.sequences, skip_special_tokens=True)
        if isinstance(row_texts, str):
            row_texts = [row_texts]
        aligned = self.processor.align_word_timestamps(
            row_texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs.get("audio_chunk_index"),
        )
        return aligned if isinstance(aligned, list) else [aligned], outputs, row_texts

    def _confidences(self, outputs: Any, row_texts: Sequence[str]) -> list[tuple[str, float | None]]:
        """받아쓴 단어를 순서대로 (단어, 확신도)로. 고른 토막마다 모델이 매긴 확률을 쓴다."""
        chosen = outputs.sequences[:, -len(outputs.logits) :]
        # 걸음마다 고른 토막의 확률만 남긴다 (모든 걸음을 한꺼번에 쌓으면 GPU 메모리를 더 쓴다)
        scores = torch.stack(
            [step.float().log_softmax(-1).gather(1, chosen[:, i : i + 1])[:, 0] for i, step in enumerate(outputs.logits)], dim=1
        ).exp().tolist()
        tokenizer = self.processor.tokenizer
        special = set(tokenizer.all_special_ids)
        known: list[tuple[str, float | None]] = []
        for ids, row_scores, text in zip(chosen.tolist(), scores, row_texts):
            kept = [(i, s) for i, s in zip(ids, row_scores) if i not in special]
            known += word_confidences(tokenizer.convert_ids_to_tokens([i for i, _ in kept]), [s for _, s in kept], text)
        return known
