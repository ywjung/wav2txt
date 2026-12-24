"""받아쓰기 + 화자 분리 + 병합을 한 번에 실행한다. CLI와 테스트 UI가 함께 쓴다."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from wav2txt.assign import (
    drop_trailing_commas,
    mark_overlaps,
    merge,
    overlap_regions,
    reassign_sentences,
    speaker_name_map,
    split_long_utterances,
)
from wav2txt.audio import boost_quiet, duration_seconds
from wav2txt.models import Turn, Utterance, Word
from wav2txt.offline import ModelPaths
from wav2txt.render import render_txt
from wav2txt.terms import Terms

Progress = Callable[[str], None]

# 받아쓰기 모델(Cohere Transcribe 2.0)이 받는 언어. 다른 값이면 모델을 불러오기 전에 알린다
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


@dataclass(frozen=True)
class Options:
    language: str | None = "ko"  # None이면 자동 감지
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    transcript_mode: str = "verbatim"

    def __post_init__(self) -> None:
        """잘못된 언어·화자 수는 받아쓰기를 시작하기 전에 알린다 (그대로 두면 받아쓰기를 다 한 뒤 pyannote가 알아보기 어려운 오류를 낸다)."""
        if self.language is not None and self.language not in LANGUAGES:
            raise ValueError(f"지원하지 않는 언어입니다: {self.language} (지원: {', '.join(LANGUAGES)}, 자동 감지: auto)")
        for name in ("num_speakers", "min_speakers", "max_speakers"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"화자 수는 1 이상의 정수여야 합니다 ({name}={value})")
        if self.min_speakers is not None and self.max_speakers is not None and self.min_speakers > self.max_speakers:
            raise ValueError(f"최소 화자 수({self.min_speakers})가 최대 화자 수({self.max_speakers})보다 큽니다")


@dataclass
class Result:
    utterances: list[Utterance]
    words: list[Word]
    turns: list[Turn]
    duration: float
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def txt(self) -> str:
        return render_txt(self.utterances)

    @property
    def speakers(self) -> list[str]:
        return list(dict.fromkeys(u.speaker for u in self.utterances))


def _noop(_: str) -> None:
    pass


class Wav2TxtPipeline:
    """두 모델을 처음 쓸 때 한 번만 불러와 메모리에 유지한다. 동시에 하나의 작업만 실행한다."""

    def __init__(self, paths: ModelPaths, device: str = "auto", terms: Terms | None = None) -> None:
        self.paths = paths
        self.requested_device = device
        self.terms = terms  # 업무 용어 교정 사전 (없으면 고치지 않는다)
        self._transcriber = None
        self._diarizer = None
        self._runtime = None
        self._lock = threading.Lock()

    @property
    def runtime(self):
        """이 컴퓨터의 장치·정밀도 (처음 물을 때 한 번 알아낸다)."""
        if self._runtime is None:
            from wav2txt.runtime import detect_runtime

            self._runtime = detect_runtime(self.requested_device)
        return self._runtime

    @property
    def device(self):
        return self.runtime.torch_device

    def load(self, progress: Progress = _noop) -> dict[str, float]:
        timings: dict[str, float] = {}
        if self._transcriber is None:
            from wav2txt.runtime import is_out_of_memory
            from wav2txt.transcribe import Transcriber

            progress("받아쓰기 모델 불러오는 중")
            t = time.perf_counter()
            try:
                self._transcriber = Transcriber(self.paths.asr, self.device, self.runtime.torch_dtype)
            except Exception as err:
                if not is_out_of_memory(err):
                    raise
                raise RuntimeError(
                    f"GPU 메모리가 모자라 받아쓰기 모델을 올리지 못했습니다 ({self.runtime.summary()}). "
                    "다른 프로그램이 GPU를 쓰고 있는지 확인하세요."
                ) from err
            timings["load_asr"] = time.perf_counter() - t
        if self._diarizer is None:
            from wav2txt.diarize import Diarizer

            progress("화자 분리 모델 불러오는 중")
            t = time.perf_counter()
            self._diarizer = Diarizer(self.paths.diarization, self.device)
            timings["load_diarization"] = time.perf_counter() - t
        return timings

    def run(self, audio: np.ndarray, options: Options = Options(), progress: Progress = _noop) -> Result:
        with self._lock:
            timings = self.load(progress)
            if len(audio) == 0:
                return Result([], [], [], 0.0, timings)
            audio = boost_quiet(audio)

            progress("받아쓰는 중")
            t = time.perf_counter()
            _, words = self._transcriber.transcribe(
                audio,
                language=options.language,
                transcript_mode=options.transcript_mode,
                progress=lambda done, total: progress(f"받아쓰는 중 ({done}/{total})" if total > 1 else "받아쓰는 중"),
            )
            timings["transcribe"] = time.perf_counter() - t
            return self._attribute(audio, words, options, progress, timings)

    def transcribe_chunk(self, audio: np.ndarray, options: Options = Options()) -> list[Word]:
        """마이크 실시간 받아쓰기: 짧은 조각 하나를 받아쓴다(단어 시간은 조각 시작 기준). 화자는 붙이지 않는다."""
        with self._lock:
            self.load()
            if len(audio) == 0:
                return []
            _, words = self._transcriber.transcribe(
                boost_quiet(audio), language=options.language, transcript_mode=options.transcript_mode
            )
            return words

    def attribute(
        self,
        audio: np.ndarray,
        words: list[Word],
        options: Options = Options(),
        progress: Progress = _noop,
        timings: dict[str, float] | None = None,
    ) -> Result:
        """이미 받아쓴 단어(마이크 실시간 받아쓰기)에 녹음 전체의 화자 분리로 화자를 붙인다."""
        with self._lock:
            timings = {**self.load(progress), **(timings or {})}
            if len(audio) == 0:
                return Result([], [], [], 0.0, timings)
            return self._attribute(boost_quiet(audio), words, options, progress, timings)

    def _attribute(
        self, audio: np.ndarray, words: list[Word], options: Options, progress: Progress, timings: dict[str, float]
    ) -> Result:
        duration = duration_seconds(audio)

        progress("화자 분리 중")
        t = time.perf_counter()
        diarization = self._diarizer.diarize(
            audio,
            num_speakers=options.num_speakers,
            min_speakers=options.min_speakers,
            max_speakers=options.max_speakers,
            progress=lambda step: progress(f"화자 분리 중 · {step}"),
        )
        if options.num_speakers is None:
            from wav2txt.diarize import merge_small_speakers

            # 자동으로 정한 화자 수에서, 말이 아주 적은 가짜 화자를 가장 비슷한 화자에 합친다
            diarization = merge_small_speakers(diarization, min_speakers=options.min_speakers or 1)
        turns = diarization.turns

        # 문장마다 목소리 특징으로 화자를 다시 확인한다 (화자 분리 시간에 포함)
        refine = None
        if diarization.centroids:
            progress("화자 분리 중 · 문장별 화자 확인")
            embed = self._diarizer.embedder(audio)
            refine = lambda ws, sp: reassign_sentences(ws, sp, embed, diarization.centroids)  # noqa: E731
        raw = merge(words, turns, refine=refine)
        timings["diarize"] = time.perf_counter() - t
        names = speaker_name_map(raw, [*turns, *diarization.speech])
        utterances = split_long_utterances([replace(u, speaker=names[u.speaker]) for u in raw])
        turns = [replace(t, speaker=names[t.speaker]) for t in turns]
        # 다른 사람이 함께 말한 발화에 표시한다 (그 사람 말은 받아쓰기에서 빠졌을 수 있다)
        regions = [replace(t, speaker=names[t.speaker]) for t in overlap_regions(diarization.speech)]
        utterances = mark_overlaps(utterances, regions)
        utterances = drop_trailing_commas(utterances)
        if self.terms is not None:
            utterances = self.terms.apply(utterances)
        return Result(utterances, words, turns, duration, timings)
