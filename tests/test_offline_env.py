import os
import socket
import subprocess
import sys

import pytest

from wav2txt.offline import (
    ASR_DIR_NAME,
    DIARIZATION_DIR_NAME,
    MODEL_DIR_ENV,
    ModelsNotFoundError,
    find_models,
    resolve_model_dir,
)


def run_python(code: str, **extra_env: str) -> str:
    env = {**os.environ, **extra_env}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_import_forces_offline_env_even_if_user_set_online():
    out = run_python(
        "import wav2txt, os; import huggingface_hub.constants as c; "
        "print(c.HF_HUB_OFFLINE, os.environ['PYANNOTE_METRICS_ENABLED'], os.environ['TRANSFORMERS_OFFLINE'])",
        HF_HUB_OFFLINE="0",
        PYANNOTE_METRICS_ENABLED="1",
    )
    assert out == "True 0 1"


def test_pyannote_telemetry_disabled_after_import():
    out = run_python(
        "import wav2txt; from pyannote.audio.telemetry.metrics import is_metrics_enabled; "
        "print(is_metrics_enabled())",
        PYANNOTE_METRICS_ENABLED="1",
    )
    assert out == "False"


def test_block_network_refuses_internet_connections():
    code = (
        "import socket; from wav2txt.offline import block_network, NetworkBlockedError\n"
        "attempts = []\n"
        "block_network(attempts)\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "try:\n"
        "    s.connect(('1.1.1.1', 443)); print('connected')\n"
        "except NetworkBlockedError:\n"
        "    print('blocked', len(attempts))\n"
        "try:\n"
        "    socket.getaddrinfo('huggingface.co', 443); print('resolved')\n"
        "except NetworkBlockedError:\n"
        "    print('blocked', len(attempts))\n"
    )
    assert run_python(code).splitlines() == ["blocked 1", "blocked 2"]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX 미지원")
def test_block_network_allows_local_unix_sockets():
    code = (
        "import socket; from wav2txt.offline import block_network\n"
        "block_network()\n"
        "a, b = socket.socketpair(socket.AF_UNIX)\n"
        "a.sendall(b'ok'); print(b.recv(2).decode())\n"
    )
    assert run_python(code) == "ok"


def test_resolve_model_dir_priority(monkeypatch, tmp_path):
    monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path / "env"))
    assert resolve_model_dir(tmp_path / "cli") == (tmp_path / "cli").resolve()
    assert resolve_model_dir(None) == (tmp_path / "env").resolve()
    monkeypatch.delenv(MODEL_DIR_ENV)
    monkeypatch.chdir(tmp_path)
    assert resolve_model_dir(None) == (tmp_path / "models").resolve()


MODEL_FILES = [
    *(f"{ASR_DIR_NAME}/{f}" for f in ("config.json", "model.safetensors", "tokenizer.json", "alignment_tokenizer/tokenizer.json")),
    *(f"{DIARIZATION_DIR_NAME}/{f}" for f in ("config.yaml", "segmentation/pytorch_model.bin", "embedding/pytorch_model.bin",
                                              "plda/plda.npz", "plda/xvec_transform.npz")),
]


def test_find_models_reports_missing(tmp_path):
    with pytest.raises(ModelsNotFoundError) as err:
        find_models(tmp_path)
    assert "받아쓰기 모델" in str(err.value) and "화자 분리 모델" in str(err.value)


def test_find_models_ok(tmp_path):
    for file in MODEL_FILES:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    paths = find_models(tmp_path)
    assert paths.asr == tmp_path / ASR_DIR_NAME


def test_missing_weights_are_reported(tmp_path):
    for file in MODEL_FILES:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    find_models(tmp_path)
    for file in MODEL_FILES:  # 복사하다 만 폴더: 설정 파일만 있고 가중치가 없으면 변환할 때에야 실패했다
        (tmp_path / file).unlink()
        with pytest.raises(ModelsNotFoundError, match=file.split("/")[-1]):
            find_models(tmp_path)
        (tmp_path / file).touch()
