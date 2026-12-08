"""pyannote community-1로 화자 구간을 구한다 (로컬 모델 폴더 전용, 텔레메트리 꺼짐)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Turn


class Diarizer:
    def __init__(self, pipeline_path: Path, device: torch.device) -> None:
        # wav2txt import 시점에 PYANNOTE_METRICS_ENABLED=0 이 설정되어 있다. 한 번 더 확실히 끈다.
        from pyannote.audio import Pipeline
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
        self.pipeline = Pipeline.from_pretrained(pipeline_path)
        if self.pipeline is None:
            raise RuntimeError(f"화자 분리 모델을 불러오지 못했습니다: {pipeline_path}")
        self.pipeline.to(device)

    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[Turn]:
        """16kHz mono 배열을 받아 화자 구간 목록을 돌려준다.

        받아쓰기와 합치기 위해 한 시점에 한 명만 남긴 exclusive 결과를 쓴다.
        배열을 직접 넘기므로 torchcodec/ffmpeg 파일 디코딩을 거치지 않는다.
        """
        waveform = torch.from_numpy(audio).unsqueeze(0)  # (channel=1, time)
        output = self.pipeline(
            {"waveform": waveform, "sample_rate": SAMPLE_RATE},
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        return [
            Turn(start=float(segment.start), end=float(segment.end), speaker=str(speaker))
            for segment, speaker in output.exclusive_speaker_diarization
        ]
