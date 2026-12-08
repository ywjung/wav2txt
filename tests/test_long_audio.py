"""긴 오디오 분할(transcribe.split_points)과 CLI 진행·시간 표시 시험 (모델 없이)."""

import numpy as np

from wav2txt.cli import ProgressLog, timing_summary
from wav2txt.transcribe import SAMPLE_RATE, split_points

SR = SAMPLE_RATE


def noise(seconds, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * SR)) * 0.1).astype(np.float32)


def test_short_audio_is_one_window():
    audio = noise(30)
    assert split_points(audio, window=60) == [0, len(audio)]


def test_cuts_land_in_silence_before_target():
    # 52~53초에 무음 → 60초 창, 10초 탐색이면 그 무음에서 잘라야 한다
    audio = np.concatenate([noise(52), np.zeros(SR, dtype=np.float32), noise(40, seed=1)])
    points = split_points(audio, window=60, search=10)
    assert len(points) == 3 and points[-1] == len(audio)
    assert 52 * SR <= points[1] <= 53 * SR


def test_windows_never_exceed_limit_and_cover_everything():
    audio = noise(25 * 60)
    points = split_points(audio, window=300, search=10)
    assert points[0] == 0 and points[-1] == len(audio)
    sizes = np.diff(points)
    assert (sizes <= 300 * SR).all() and (sizes[:-1] >= 290 * SR).all()
    assert len(points) - 1 == 6  # 25분 / (약 4분 50초~5분)


def test_progress_log_throttles_percent_updates():
    lines, now = [], [0.0]
    log = ProgressLog(interval=5.0, clock=lambda: now[0], write=lines.append)
    log("받아쓰는 중 (0/3)")
    log("받아쓰는 중 (1/3)")  # 같은 단계, 5초 안 → 생략
    now[0] = 6.0
    log("받아쓰는 중 (2/3)")  # 5초 지남 → 기록
    log("화자 분리 중 · 목소리 특징 추출 10%")  # 단계 바뀜 → 바로 기록
    log("화자 분리 중 · 목소리 특징 추출 20%")  # 생략
    assert lines == ["받아쓰는 중 (0/3)...", "받아쓰는 중 (2/3)...", "화자 분리 중 · 목소리 특징 추출 10%..."]


def test_timing_summary_lists_each_stage():
    text = timing_summary({"load_asr": 2.0, "load_diarization": 1.0, "transcribe": 5.5, "diarize": 11.2}, 20.4)
    assert text == "모델 불러오기 3.0초 · 받아쓰기(TXT 변환) 5.5초 · 화자 분리 11.2초 · 합계 20.4초"
