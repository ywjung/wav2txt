"""Cohere Transcribe 2.0으로 받아쓰고 단어별 시간을 구한다 (로컬 모델 폴더 전용)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Word

# 긴 오디오는 이 길이(초)씩 나눠 받아쓴다. processor는 오디오를 35초 조각으로 나눈 뒤 모든 조각을 한 번에
# 모델에 넣으므로, 통째로 넣으면 메모리가 길이에 비례해 커진다(M4 Max 측정, 60분 녹음: GPU 24.5GB).
# 10분씩 넣으면 길이와 관계없이 GPU 최대 약 8.8GB(모델만 5.1GB)로, 화자 분리 단계의 최대(약 10.4GB)보다 작다.
# 5분으로 줄이면 7.0GB지만 10% 정도 느려진다.
WINDOW_SECONDS = 600.0
SPLIT_SEARCH_SECONDS = 10.0  # 경계 직전 이 구간에서 가장 조용한 곳을 골라 자른다(말 중간을 자르지 않도록)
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


class Transcriber:
    def __init__(self, model_path: Path, device: torch.device, dtype: torch.dtype) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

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

        window초보다 길면 조용한 지점에서 나눠 차례로 받아쓰고 단어 시간을 원래 위치로 옮겨 합친다.
        progress(완료한 구간 수, 전체 구간 수)로 진행 상황을 알린다. window=None이면 통째로 넣는다.
        """
        points = split_points(audio, window) if window else [0, len(audio)]
        total = len(points) - 1
        texts: list[str] = []
        words: list[Word] = []
        for i, (start, end) in enumerate(zip(points, points[1:])):
            if progress:
                progress(i, total)
            text, part = self._transcribe_window(audio[start:end], language, transcript_mode)
            offset = start / SAMPLE_RATE
            texts.append(text.strip())
            words.extend(Word(w.text, w.start + offset, w.end + offset) for w in part)
            if total > 1 and self.model.device.type == "mps":
                torch.mps.empty_cache()  # 다음 구간·화자 분리가 쓸 수 있게 캐시를 돌려준다
        if progress:
            progress(total, total)
        return " ".join(t for t in texts if t), words

    def _transcribe_window(
        self, audio: np.ndarray, language: str | None, transcript_mode: str
    ) -> tuple[str, list[Word]]:
        """35초가 넘는 오디오는 processor가 조용한 지점에서 나누고(audio_chunk_index),
        align_word_timestamps가 조각별 시간을 원래 오디오 기준으로 되돌려 합친다.
        """
        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=transcript_mode
        ).to(self.model.device, dtype=self.model.dtype)
        outputs = self.model.generate(**inputs, return_alignment_logits=True)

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
        result = aligned[0] if isinstance(aligned, list) else aligned
        words = [
            Word(text=c["text"], start=float(c["timestamp"][0]), end=float(c["timestamp"][1]))
            for c in result["chunks"]
        ]
        return result["text"], words
