"""통합 테스트: 실제 모델로 전체 흐름을 네트워크 없이 실행한다.

    uv run pytest -m integration

필요한 것: ./models (scripts/prepare_bundle.py --models-only --output .)
           samples/ko_aba.wav (claudedocs/implementation-plan.md의 '8. 테스트 계획' 참고)
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "ko_aba.wav"
MODELS = ROOT / "models"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (MODELS / "REVISIONS.json").is_file(), reason="models 폴더 없음"),
    pytest.mark.skipif(not SAMPLE.is_file(), reason="samples/ko_aba.wav 없음"),
]


def test_cli_runs_fully_offline(tmp_path):
    out = tmp_path / "out.txt"
    # 프록시 변수를 일부러 엉뚱한 곳으로 두어, 혹시 접속 시도가 있으면 확실히 실패하게 한다
    env = {
        **os.environ,
        "WAV2TXT_MODEL_DIR": str(MODELS),
        "HF_HUB_OFFLINE": "0",  # 사용자가 온라인으로 설정해 두어도 wav2txt가 강제로 덮어써야 한다
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9",
    }
    result = subprocess.run(
        [sys.executable, "-m", "wav2txt.cli", str(SAMPLE), "-o", str(out), "--num-speakers", "2"],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "차단된 네트워크 연결 시도" not in result.stderr, result.stderr

    lines = out.read_text(encoding="utf-8").splitlines()
    speakers = [line.split("] ", 1)[1].split(":", 1)[0] for line in lines]
    assert speakers == ["화자1", "화자2", "화자1"]
    assert "에어로스미스는" in lines[1]
    assert lines[1].startswith("[00:00:29")  # 화자2 음성은 26.5초에 시작, 앞쪽 무음 약 2.6초
