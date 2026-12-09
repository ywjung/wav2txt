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

# 화자 수를 자동으로 정할 때, 말한 시간이 이보다 적은 화자(두 조건 모두)는 실제 사람이 아니라
# 한 사람이 쪼개진 것으로 보고 평균 목소리가 가장 가까운 화자에 합친다 (claudedocs 16절).
SMALL_SPEAKER_SECONDS = 10.0
SMALL_SPEAKER_SHARE = 0.03  # 전체 말 시간 대비


@dataclass
class Diarization:
    turns: list[Turn]
    # 화자 라벨 → 그 화자의 평균 목소리 특징 (pyannote가 화자를 묶을 때 쓴 중심값). 없으면 빈 dict
    centroids: dict[str, np.ndarray] = field(default_factory=dict)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def merge_small_speakers(
    diarization: Diarization,
    min_speakers: int = 1,
    max_seconds: float = SMALL_SPEAKER_SECONDS,
    max_share: float = SMALL_SPEAKER_SHARE,
) -> Diarization:
    """말한 시간이 아주 적은 화자를 평균 목소리가 가장 가까운 화자에 합친다.

    화자 수를 자동으로 정하면 한 사람의 짧은 말 몇 조각이 따로 화자 하나가 되곤 한다.
    평균 목소리 거리만으로는 이런 가짜 화자와 목소리가 비슷한 실제 두 사람을 가를 수 없어서
    (시험 녹음에서 가짜 화자 0.59, 실제 두 사람 0.51), 말한 시간이 max_seconds초 미만이면서
    전체의 max_share 미만인 화자만 합친다. 가장 적게 말한 화자부터 하나씩 합치고, min_speakers명 아래로는 줄이지 않는다.
    합친 화자는 centroids에서도 빠지므로 뒤의 문장 단위 확인이 그 화자로 옮기지 않는다.
    """
    turns = list(diarization.turns)
    centroids = dict(diarization.centroids)
    while len(centroids) > max(min_speakers, 1):
        seconds = {spk: 0.0 for spk in centroids}
        for t in turns:
            if t.speaker in seconds:
                seconds[t.speaker] += t.end - t.start
        total = sum(t.end - t.start for t in turns)
        small = min(seconds, key=seconds.__getitem__)
        if total <= 0 or seconds[small] >= max_seconds or seconds[small] / total >= max_share:
            break
        target_vector = centroids.pop(small)
        target = min(centroids, key=lambda spk: _cosine_distance(target_vector, centroids[spk]))
        turns = [Turn(t.start, t.end, target) if t.speaker == small else t for t in turns]
    if len(centroids) == len(diarization.centroids):
        return diarization
    return Diarization(_join_touching(turns), centroids)


def _join_touching(turns: list[Turn]) -> list[Turn]:
    """시간 순으로 맞닿은 같은 화자 구간을 하나로 잇는다 (합친 뒤 생기는 이음매 정리)."""
    out: list[Turn] = []
    for t in sorted(turns, key=lambda t: t.start):
        if out and out[-1].speaker == t.speaker and t.start - out[-1].end <= 1e-6:
            out[-1] = Turn(out[-1].start, max(out[-1].end, t.end), t.speaker)
        else:
            out.append(t)
    return out


class SkipSilentEmbedding:
    """pyannote 임베딩 모델을 감싸, 말이 한 프레임도 없는 (창, 화자 칸)의 목소리 특징은 계산하지 않고 NaN으로 채운다.

    pyannote는 10초 창마다 화자 칸 3개의 특징을 모두 구하는데, 시험 녹음에서 38~51%가 그 창에서 말하지 않은 빈 칸이었다.
    빈 칸은 화자 묶기에 쓰이지 않고(말한 프레임이 적은 칸은 학습에서 빠지고, 배정에서는 가장 낮은 점수로 덮인다)
    NaN은 pyannote가 "특징 없음"으로 다루는 값이라, 결과(화자 구간·평균 목소리)는 그대로이고 시간만 준다
    (10분 녹음 화자 분리 10.5초 → 6.4초, claudedocs 19절).
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    def __getattr__(self, name: str) -> Any:
        if name == "model":  # 초기화 전(복사 등)에 무한 재귀를 막는다
            raise AttributeError(name)
        return getattr(self.model, name)

    def __call__(self, waveforms: torch.Tensor, masks: torch.Tensor | None = None) -> np.ndarray:
        if masks is None:  # 문장 특징(Diarizer.embedder)은 마스크 없이 부른다
            return self.model(waveforms)
        keep = masks.sum(dim=1) > 0
        if bool(keep.all()):
            return self.model(waveforms, masks=masks)
        if not bool(keep.any()):
            return np.full((len(keep), self.model.dimension), np.nan, dtype=np.float32)
        vectors = np.asarray(self.model(waveforms[keep], masks=masks[keep]))
        out = np.full((len(keep), vectors.shape[1]), np.nan, dtype=vectors.dtype)
        out[keep.numpy()] = vectors
        return out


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
        if getattr(self.pipeline, "_embedding", None) is not None:  # pyannote 내부 속성. 없으면 그대로 둔다
            self.pipeline._embedding = SkipSilentEmbedding(self.pipeline._embedding)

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

            def run(batch: list[tuple[int, np.ndarray]]) -> None:
                waveforms = torch.from_numpy(np.stack([c for _, c in batch]))[:, None, :]
                vectors = np.asarray(model(waveforms))
                for (i, _), vector in zip(batch, vectors):
                    out[i] = vector if np.all(np.isfinite(vector)) else None

            # 잘라 낸 소리는 한 묶음씩만 들고 있는다 (3시간 회의 문장 수천 개를 한꺼번에 자르면 창 하나 640KB라 GB 단위가 된다)
            batch: list[tuple[int, np.ndarray]] = []
            for i, span in enumerate(spans):
                c = crop(*span)
                if c is not None:
                    batch.append((i, c))
                if len(batch) == batch_size:
                    run(batch)
                    batch = []
            if batch:
                run(batch)
            return out

        return embed
