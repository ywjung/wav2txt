"""받아쓰기 + 화자 분리 + 병합을 한 번에 실행한다. CLI와 테스트 UI가 함께 쓴다."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from wav2txt.assign import (
    DEFAULT_SPEAKER,
    drop_trailing_commas,
    mark_overlaps,
    merge,
    overlap_regions,
    reassign_sentences,
    speaker_name_map,
    split_long_utterances,
)
from wav2txt.audio import boost_quiet, duration_seconds
from wav2txt.call_roles import call_roles
from wav2txt.models import Turn, Utterance, Word
from wav2txt.offline import ModelPaths
from wav2txt.render import render_txt
from wav2txt.terms import Terms

Progress = Callable[[str], None]

# 받아쓰기 모델(Cohere Transcribe 2.0)이 받는 언어. 다른 값이면 모델을 불러오기 전에 알린다
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")

# 화자 분리가 실패해 화자를 모를 때의 이름. '화자1'이면 한 사람이 다 말한 것으로 읽히고, --speaker-names의 첫 이름이 모든 줄에 붙는다
UNKNOWN_SPEAKER = "화자 미확인"


class JobCancelled(Exception):
    """취소한 작업. 진행 알림(progress)에서 올리면 파이프라인이 멈춘다 (실패로 보고 대신할 결과를 만들지 않는다)."""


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
    warnings: list[str] = field(default_factory=list)  # 결과가 온전하지 않은 까닭 (예: 화자 분리 실패)
    # 자신 없는 곳을 한 번 더 들었을 때 {시작 시각: 다르게 들린 말}. 다시 듣지 않았으면 None (second_hearing.py)
    second: dict[float, str] | None = None

    @property
    def txt(self) -> str:
        return render_txt(self.utterances)

    @property
    def speakers(self) -> list[str]:
        return list(dict.fromkeys(u.speaker for u in self.utterances))

    @property
    def roles(self) -> dict[str, str]:
        """고객센터 통화로 보이면 {화자 이름: 상담원 또는 고객}. 이름을 바꿀지는 부르는 쪽이 정한다."""
        return call_roles(self.utterances)


def _noop(_: str) -> None:
    pass


WITHOUT_SPEAKERS = "화자 구분 없이 받아쓴 내용만 남깁니다."


def _diarization_warning(err: Exception) -> str:
    from wav2txt.runtime import is_out_of_memory

    if is_out_of_memory(err):
        return (
            f"메모리가 모자라 화자 분리를 하지 못했습니다. {WITHOUT_SPEAKERS} "
            "다른 프로그램이 GPU를 쓰고 있는지 확인하고 다시 변환해 보세요"
        )
    return f"화자 분리에 실패했습니다. {WITHOUT_SPEAKERS} ({type(err).__name__}: {err})"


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
        """모델을 미리 불러온다. 그 사이에 온 작업은 다 불러올 때까지 기다린다(동시에 부르면 둘 다 망가진다)."""
        with self._lock:
            return self._load(progress)

    def _load(self, progress: Progress = _noop) -> dict[str, float]:
        """아직 없는 모델만 불러온다. self._lock을 잡고 부른다."""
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
            timings = self._load(progress)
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
            self._load()
            if len(audio) == 0:
                return []
            _, words = self._transcriber.transcribe(
                boost_quiet(audio), language=options.language, transcript_mode=options.transcript_mode
            )
            return words

    def transcribe_clips(self, clips: Sequence[np.ndarray], options: Options = Options()) -> list[list[Word]]:
        """짧은 조각 여럿을 한꺼번에 받아쓴다(단어 시간은 조각마다 그 시작 기준). 조각의 순서대로 돌려준다."""
        with self._lock:
            self._load()
            return self._transcriber.transcribe_clips(
                [boost_quiet(clip) for clip in clips], language=options.language, transcript_mode=options.transcript_mode
            )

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
            timings = {**self._load(progress), **(timings or {})}
            if len(audio) == 0:
                return Result([], [], [], 0.0, timings)
            return self._attribute(boost_quiet(audio), words, options, progress, timings)

    def _attribute(
        self, audio: np.ndarray, words: list[Word], options: Options, progress: Progress, timings: dict[str, float]
    ) -> Result:
        """단어에 화자를 붙인다. 화자 분리가 실패하면 이미 받아쓴 말을 버리지 않고 화자 구분 없이 돌려준다(warnings에 까닭)."""
        duration = duration_seconds(audio)
        warnings: list[str] = []

        progress("화자 분리 중")
        t = time.perf_counter()
        try:
            raw, turns, speech = self._assign_speakers(audio, words, options, progress)
            names = speaker_name_map(raw, [*turns, *speech])
        except JobCancelled:
            raise
        except Exception as err:  # noqa: BLE001  어떤 까닭이든 끝난 받아쓰기는 남긴다
            warnings.append(_diarization_warning(err))
            raw, turns, speech = merge(words, []), [], []
            names = {DEFAULT_SPEAKER: UNKNOWN_SPEAKER}
        timings["diarize"] = time.perf_counter() - t

        utterances = split_long_utterances([replace(u, speaker=names[u.speaker]) for u in raw])
        turns = [replace(t, speaker=names[t.speaker]) for t in turns]
        # 다른 사람이 함께 말한 발화에 표시한다 (그 사람 말은 받아쓰기에서 빠졌을 수 있다)
        regions = [replace(t, speaker=names[t.speaker]) for t in overlap_regions(speech)]
        utterances = mark_overlaps(utterances, regions)
        utterances = drop_trailing_commas(utterances)
        if self.terms is not None:
            utterances = self.terms.apply(utterances)
        return Result(utterances, words, turns, duration, timings, warnings)

    def _assign_speakers(
        self, audio: np.ndarray, words: list[Word], options: Options, progress: Progress
    ) -> tuple[list[Utterance], list[Turn], list[Turn]]:
        """(화자를 붙인 발화, 화자 구간, 겹침을 그대로 둔 화자 구간). 화자 이름은 모델의 라벨 그대로다."""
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

        # 문장마다 목소리 특징으로 화자를 다시 확인한다 (화자 분리 시간에 포함)
        refine = None
        if diarization.centroids:
            progress("화자 분리 중 · 문장별 화자 확인")
            embed = self._diarizer.embedder(audio)
            refine = lambda ws, sp: reassign_sentences(ws, sp, embed, diarization.centroids)  # noqa: E731
        return merge(words, diarization.turns, refine=refine), diarization.turns, diarization.speech
