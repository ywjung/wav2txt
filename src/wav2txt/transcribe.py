"""Cohere Transcribe 2.0으로 받아쓰고 단어별 시간을 구한다 (로컬 모델 폴더 전용)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wav2txt.models import Word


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
    ) -> tuple[str, list[Word]]:
        """16kHz mono 배열을 받아 (전체 텍스트, 단어 목록)을 돌려준다.

        35초가 넘는 오디오는 processor가 조용한 지점에서 나누고(audio_chunk_index),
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
