"""마이크 실시간 받아쓰기: 들어오는 소리를 말이 끊긴 곳(쉼)에서 잘라 조각마다 받아쓴다.

받아쓰기 모델(Cohere Transcribe 2.0)은 스트리밍을 지원하지 않으므로, 쉼마다 조각을 잘라 따로 받아쓴다
(조각 2~20초를 0.14~0.62초에 처리, M4 Max). 화자 분리는 녹음 전체를 봐야 하므로 녹음을 마친 뒤
Wav2TxtPipeline.attribute가 한 번에 화자를 붙인다.

쉼 찾기는 소리 크기만 본다: 20ms 프레임의 RMS가 배경 소음 바닥값보다 10dB 이상 크면 말소리로 본다.
바닥값은 더 조용한 프레임이 오면 바로 내려가고, 올라갈 때는 초당 FLOOR_RISE_DB_PER_SECOND만큼만 오른다
(쉼 없이 계속 말해도 바닥값이 말소리 크기까지 올라가 말을 놓치지 않게).
마이크를 켠 직후나 음소거한 동안의 값이 0인 소리로는 배경 소음을 알 수 없으므로, 그때는 바닥값을 조용한 방 정도로 둔다.
쉼을 못 찾고 조각이 MAX_SEGMENT_SECONDS를 넘으면 끝 SPLIT_SEARCH_SECONDS 안에서 가장 조용한 곳에서 자른다.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Word

FRAME = int(0.02 * SAMPLE_RATE)  # 20ms
PAUSE_SECONDS = 0.5  # 이만큼 조용하면 말이 끊긴 것으로 보고 자른다
LEAD_SECONDS = 0.3  # 조각 앞뒤에 남길 조용한 부분
MIN_SPEECH_SECONDS = 0.15  # 말소리가 이보다 적은 조각은 받아쓰지 않는다(잡음)
MAX_SEGMENT_SECONDS = 15.0
SPLIT_SEARCH_SECONDS = 5.0
FLOOR_RISE_DB_PER_SECOND = 0.3
SPEECH_ABOVE_FLOOR = 10 ** (10 / 20)  # 10dB
MIN_SPEECH_RMS = 0.001  # 약 -60dBFS. 완전히 조용한 입력에서 작은 잡음을 말로 보지 않게 (0.003이면 AMI 원거리 말소리를 놓쳤다)
# 값이 정확히 0인 샘플이 이 비율 이상인 프레임은 소리가 없는 것(디지털 무음)으로 본다. 마이크로 들어온 소리는 조용해도 잡음이 있다.
# 바닥값을 0으로 내리면 그 뒤의 보통 소음이 몇 분 동안 모두 말소리로 보여, 쉼을 못 찾고 15초마다 말 중간을 잘랐다.
# 그렇다고 건너뛰기만 하면 바로 이어진 첫 말소리를 바닥값으로 삼아 말을 놓친다 → BLANK_FLOOR로 둔다
BLANK_SHARE = 0.25
BLANK_FLOOR = MIN_SPEECH_RMS
MAX_LIVE_SECONDS = 4 * 3600  # 한 녹음의 최대 길이(메모리: 16kHz float32로 약 920MB). 넘으면 녹음을 마치고 화자를 붙인다

Transcribe = Callable[[np.ndarray], list[Word]]


class _Buffer:
    """뒤에 계속 붙이는 float32 배열 (용량을 두 배씩 늘린다)."""

    def __init__(self) -> None:
        self._data = np.zeros(SAMPLE_RATE * 60, dtype=np.float32)
        self.size = 0

    def append(self, samples: np.ndarray) -> None:
        need = self.size + len(samples)
        if need > len(self._data):
            grown = np.zeros(max(need, 2 * len(self._data)), dtype=np.float32)
            grown[: self.size] = self._data[: self.size]
            self._data = grown
        self._data[self.size : need] = samples
        self.size = need

    def view(self, start: int = 0, end: int | None = None) -> np.ndarray:
        return self._data[start : self.size if end is None else min(end, self.size)]


class PauseSegmenter:
    """소리를 받아 쌓아 두고, 말이 끝난 조각의 (시작 샘플, 끝 샘플)을 돌려준다."""

    def __init__(self) -> None:
        self.audio = _Buffer()
        self._rms = np.zeros(0, dtype=np.float32)  # 완성된 프레임마다 RMS
        self._speech = np.zeros(0, dtype=bool)  # 프레임마다 말소리 여부 (그 시점의 바닥값 기준)
        self._floor: float | None = None
        self._next = 0  # 아직 조각으로 내보내지 않은 첫 프레임

    def push(self, samples: np.ndarray) -> list[tuple[int, int]]:
        self.audio.append(np.asarray(samples, dtype=np.float32))
        done = len(self._rms)
        whole = self.audio.size // FRAME
        if whole > done:
            frames = self.audio.view(done * FRAME, whole * FRAME).reshape(-1, FRAME)
            rms = np.sqrt(np.mean(frames * frames, axis=1))
            self._rms = np.concatenate([self._rms, rms])
            self._speech = np.concatenate([self._speech, self._classify(rms, np.mean(frames == 0, axis=1) >= BLANK_SHARE)])
        return self._cut(final=False)

    def flush(self) -> list[tuple[int, int]]:
        """녹음을 마칠 때: 남은 소리에 말이 있으면 마지막 조각으로 돌려준다."""
        return self._cut(final=True)

    def _classify(self, rms: np.ndarray, blank: np.ndarray) -> np.ndarray:
        rise = 10 ** (FLOOR_RISE_DB_PER_SECOND * FRAME / SAMPLE_RATE / 20)
        speech = np.zeros(len(rms), dtype=bool)
        for i, r in enumerate(rms):
            if blank[i]:
                self._floor = BLANK_FLOOR if self._floor is None else min(self._floor, BLANK_FLOOR)
                continue
            r = float(r)
            self._floor = r if self._floor is None else min(r, max(self._floor, 1e-5) * rise)
            speech[i] = r > max(MIN_SPEECH_RMS, self._floor * SPEECH_ABOVE_FLOOR)
        return speech

    def _cut(self, final: bool) -> list[tuple[int, int]]:
        pause, lead = int(PAUSE_SECONDS * SAMPLE_RATE / FRAME), int(LEAD_SECONDS * SAMPLE_RATE / FRAME)
        max_frames = int(MAX_SEGMENT_SECONDS * SAMPLE_RATE / FRAME)
        min_speech = int(MIN_SPEECH_SECONDS * SAMPLE_RATE / FRAME)
        segments: list[tuple[int, int]] = []
        while True:
            total = len(self._rms)
            speech = self._speech[self._next :]
            if not speech.any():
                # 조용한 구간은 앞 여유만 남기고 건너뛴다 (조각 길이를 말 시작부터 세도록)
                self._next = total if final else max(self._next, total - lead)
                break
            first = int(np.argmax(speech))
            cut = _first_pause_end(speech, first, pause)
            tail = lead  # 쉼에서 자르면 뒤에 조용한 부분을 조금 붙인다
            if cut is None and len(speech) - first >= max_frames:
                # 말 시작부터 MAX_SEGMENT_SECONDS가 지나도록 쉼이 없으면, 그 끝 SPLIT_SEARCH_SECONDS 안에서
                # 가장 조용한 프레임 뒤를 자른다 (말이 이어질 수 있어 뒤에 붙이지 않음)
                search = int(SPLIT_SEARCH_SECONDS * SAMPLE_RATE / FRAME)
                limit = first + max_frames
                window = self._rms[self._next + limit - search : self._next + limit]
                cut, tail = limit - search + int(np.argmin(window)) + 1, 0
            if cut is None:
                if not final:
                    break
                cut, tail = len(speech), 0
            start = (self._next + max(0, first - lead)) * FRAME
            end = (self._next + min(cut + tail, len(speech))) * FRAME
            if final and cut == len(speech):
                end = self.audio.size  # 마지막 덜 찬 프레임까지
            if int(speech[:cut].sum()) >= min_speech:
                segments.append((start, end))
            self._next += cut
        return segments


def _first_pause_end(speech: np.ndarray, first: int, pause: int) -> int | None:
    """first 이후 처음으로 pause 프레임 이상 조용한 곳의 시작 위치. 없으면 None."""
    run = 0
    for i in range(first, len(speech)):
        run = 0 if speech[i] else run + 1
        if run >= pause:
            return i - run + 1
    return None


def _to_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE or not len(samples):
        return samples
    import torch
    import torchaudio.functional as F

    return F.resample(torch.from_numpy(samples), rate, SAMPLE_RATE).numpy()


class LiveSession:
    """마이크 녹음 하나. feed로 소리를 받을 때마다 끝난 문장을 받아써 돌려준다. 여러 스레드에서 불러도 된다."""

    def __init__(self, transcribe: Transcribe, max_seconds: float = MAX_LIVE_SECONDS) -> None:
        self.id = uuid.uuid4().hex[:12]
        self._transcribe = transcribe
        self._max_samples = int(max_seconds * SAMPLE_RATE)
        self._segmenter = PauseSegmenter()
        self._lock = threading.Lock()
        self._received = 0  # 지금까지 받은 샘플 수 (보낸 쪽 샘플레이트 기준)
        self.words: list[Word] = []
        self.lines: list[dict[str, float | str]] = []
        self.transcribe_seconds = 0.0
        self.errors: list[str] = []  # 받아쓰기에 실패한 조각 (소리는 그대로 남고 글자만 빠진다)
        self.closed = False

    @property
    def duration(self) -> float:
        return self._segmenter.audio.size / SAMPLE_RATE

    def feed(self, samples: np.ndarray, rate: int = SAMPLE_RATE, start: int | None = None) -> list[dict[str, float | str]]:
        """mono 소리를 이어 붙이고, 새로 받아쓴 줄들을 돌려준다.

        start는 이 소리가 녹음의 몇 번째 샘플(rate 기준)부터인지다. 답이 전달되지 않으면 보낸 쪽은 서버가 받은 줄 모르고
        같은 소리를 다시 보내므로, 이미 받은 부분은 건너뛴다.

        받은 소리는 받아쓰기 성공 여부와 관계없이 정확히 한 번 저장된다. 조각 받아쓰기가 실패해도 예외를 올리지 않고
        errors에 남긴다(예외를 올리면 보낸 쪽이 같은 소리를 다시 보내 녹음이 겹치고 뒤 시간이 모두 밀린다).
        """
        with self._lock:
            if self.closed:
                raise ValueError("이미 끝난 녹음입니다")
            if start is not None:
                samples = samples[max(0, self._received - start) :]
            received = self._received + len(samples)
            samples = _to_16k(samples, rate)
            if self._segmenter.audio.size + len(samples) > self._max_samples:
                raise ValueError(f"녹음은 최대 {self._max_samples // SAMPLE_RATE // 60}분까지 받습니다")
            segments = self._segmenter.push(samples)
            self._received = received
            return self._run(segments)

    def finish(self) -> np.ndarray:
        """녹음을 마친다: 남은 소리를 받아쓰고 녹음 전체 소리를 돌려준다."""
        with self._lock:
            if not self.closed:
                self.closed = True
                self._run(self._segmenter.flush())
            return self._segmenter.audio.view().copy()

    def _run(self, segments: list[tuple[int, int]]) -> list[dict[str, float | str]]:
        new: list[dict[str, float | str]] = []
        for start, end in segments:
            offset = start / SAMPLE_RATE
            t = time.perf_counter()
            try:
                part = self._transcribe(self._segmenter.audio.view(start, end))
            except Exception as err:  # noqa: BLE001  조각 하나의 실패로 녹음 전체를 멈추지 않는다
                self.errors.append(f"{offset:.1f}~{end / SAMPLE_RATE:.1f}초 받아쓰기 실패 ({type(err).__name__}: {err})")
                continue
            finally:
                self.transcribe_seconds += time.perf_counter() - t
            words = [replace(w, start=w.start + offset, end=w.end + offset) for w in part if w.text.strip()]
            if not words:
                continue
            self.words.extend(words)
            line = {
                "start": round(words[0].start, 3),
                "end": round(words[-1].end, 3),
                "text": " ".join(w.text.strip() for w in words),
            }
            self.lines.append(line)
            new.append(line)
        return new
