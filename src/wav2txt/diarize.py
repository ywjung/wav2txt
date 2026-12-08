"""pyannote community-1로 화자 구간을 구한다 (로컬 모델 폴더 전용, 텔레메트리 꺼짐)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wav2txt.audio import SAMPLE_RATE
from wav2txt.models import Turn

# pyannote가 진행 상황을 알리는 단계 이름 → 화면에 보일 이름
STEP_NAMES = {"segmentation": "말소리 구간 찾기", "embeddings": "목소리 특징 추출"}

# 문장 목소리 특징(Diarizer.embedder)의 고정 창 길이: pyannote community-1이 화자 평균을 만들 때 쓰는 창 길이와 같다
EMBED_WINDOW = 10.0  # 초
MIN_EMBED_SECONDS = 0.5  # 이보다 짧은 구간은 특징을 구하지 않는다


@dataclass
class Diarization:
    turns: list[Turn]
    # 화자 라벨 → 그 화자의 평균 목소리 특징 (pyannote가 화자를 묶을 때 쓴 중심값). 없으면 빈 dict
    centroids: dict[str, np.ndarray] = field(default_factory=dict)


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
        progress: Callable[[str], None] | None = None,
    ) -> Diarization:
        """16kHz mono 배열을 받아 화자 구간 목록과 화자별 평균 목소리 특징을 돌려준다.

        받아쓰기와 합치기 위해 한 시점에 한 명만 남긴 exclusive 결과를 쓴다.
        배열을 직접 넘기므로 torchcodec/ffmpeg 파일 디코딩을 거치지 않는다.
        progress에는 "목소리 특징 추출 40%" 같은 단계별 진행 상황을 넘긴다.
        """

        def hook(step: str, _artifact: Any, file: Any = None, total: int | None = None, completed: int | None = None) -> None:
            if progress is None or step not in STEP_NAMES:
                return
            name = STEP_NAMES[step]
            progress(f"{name} {100 * completed // total}%" if total and completed is not None else name)

        waveform = torch.from_numpy(audio).unsqueeze(0)  # (channel=1, time)
        output = self.pipeline(
            {"waveform": waveform, "sample_rate": SAMPLE_RATE},
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            hook=hook,
        )
        turns = [
            Turn(start=float(segment.start), end=float(segment.end), speaker=str(speaker))
            for segment, speaker in output.exclusive_speaker_diarization
        ]
        centroids: dict[str, np.ndarray] = {}
        embeddings = getattr(output, "speaker_embeddings", None)
        if embeddings is not None:
            # speaker_embeddings는 speaker_diarization.labels() 순서. 값이 없는(NaN) 화자는 뺀다
            for label, vector in zip(output.speaker_diarization.labels(), np.asarray(embeddings)):
                if np.all(np.isfinite(vector)):
                    centroids[str(label)] = vector
        return Diarization(turns, centroids)

    def embedder(self, audio: np.ndarray, batch_size: int = 32) -> Callable[[list[tuple[float, float]]], list[np.ndarray | None]]:
        """audio의 여러 (시작초, 끝초) 구간 목소리 특징을 구하는 함수. 화자 분리와 같은 임베딩 모델을 쓴다.

        구간 소리를 되풀이해 고정 길이 창(EMBED_WINDOW초)을 채운다.
        구간마다 길이가 다르면 MPS가 길이마다 새로 컴파일해 느려지므로, 길이를 고정하고 묶어서 계산한다.
        창보다 긴 구간은 가운데 EMBED_WINDOW초만 쓴다.
        """
        model = getattr(self.pipeline, "_embedding", None)  # pyannote 내부 속성. 없으면 다시 확인을 건너뛴다
        window = int(EMBED_WINDOW * SAMPLE_RATE)

        def crop(start: float, end: float) -> np.ndarray | None:
            # 구간 소리를 되풀이해 창을 채운다. 옆 화자 소리(목소리 특징이 섞임)나 0(입력 특징이 왜곡됨)으로
            # 채우면 시험 녹음에서 오히려 화자를 망쳤다. 되풀이하면 그 사람 목소리만 들어간다.
            a = max(0, int(start * SAMPLE_RATE))
            b = min(len(audio), int(np.ceil(end * SAMPLE_RATE)))
            if b - a > window:  # 긴 구간은 가운데만
                a += (b - a - window) // 2
                b = a + window
            if (b - a) / SAMPLE_RATE < MIN_EMBED_SECONDS:
                return None
            return np.resize(audio[a:b].astype(np.float32), window)  # np.resize는 앞에서부터 되풀이해 채운다

        def embed(spans: list[tuple[float, float]]) -> list[np.ndarray | None]:
            out: list[np.ndarray | None] = [None] * len(spans)
            if model is None:
                return out
            items = [(i, c) for i, c in ((i, crop(*span)) for i, span in enumerate(spans)) if c is not None]
            for k in range(0, len(items), batch_size):
                batch = items[k : k + batch_size]
                waveforms = torch.from_numpy(np.stack([c for _, c in batch]))[:, None, :]
                vectors = np.asarray(model(waveforms))
                for (i, _), vector in zip(batch, vectors):
                    out[i] = vector if np.all(np.isfinite(vector)) else None
            return out

        return embed
