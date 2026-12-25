"""오프라인 구동 보장: 네트워크 차단 설정과 로컬 모델 경로 확인.

`wav2txt` 패키지를 import하는 순간 `enforce_offline_env()`가 실행되므로
transformers, huggingface_hub, pyannote가 불리기 전에 오프라인 설정이 적용된다.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

# 라이브러리 import 전에 강제로 설정할 환경변수 (사용자가 다른 값을 넣어 두었더라도 덮어쓴다)
OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",  # Hugging Face 허브 접속 차단
    "TRANSFORMERS_OFFLINE": "1",  # transformers 원격 파일 조회 차단
    "HF_HUB_DISABLE_TELEMETRY": "1",  # HF 사용 통계 전송 차단
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "PYANNOTE_METRICS_ENABLED": "0",  # pyannote 텔레메트리(otel.pyannote.ai) 차단. 기본값이 켜짐
    "DO_NOT_TRACK": "1",
}

ASR_DIR_NAME = "cohere-transcribe-2.0"
DIARIZATION_DIR_NAME = "speaker-diarization-community-1"
MODEL_DIR_ENV = "WAV2TXT_MODEL_DIR"
# 실행에 꼭 필요한 파일
ASR_FILES = ("config.json", "model.safetensors", "tokenizer.json", "alignment_tokenizer/tokenizer.json")
DIARIZATION_FILES = (
    "config.yaml", "segmentation/pytorch_model.bin", "embedding/pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz",
)


def enforce_offline_env() -> None:
    os.environ.update(OFFLINE_ENV)


class NetworkBlockedError(ConnectionError):
    """오프라인 모드에서 네트워크 연결을 시도했을 때 발생."""


_INET_FAMILIES = {socket.AF_INET, socket.AF_INET6}
_blocked = False
_allowed_local: set[tuple[str, int]] = set()


def allow_local(host: str, port: int) -> None:
    """네트워크를 막은 뒤에도 이 컴퓨터 안의 주소 하나에는 연결할 수 있게 한다 (요약에 쓰는 Ollama).

    host는 127.0.0.1 같은 숫자 주소여야 한다. 다른 컴퓨터의 주소나 이름이면 ValueError.
    """
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError(f"이 컴퓨터의 주소가 아닙니다: {host}")
    _allowed_local.add((host, port))


def _is_allowed(address: object) -> bool:
    return isinstance(address, tuple) and address[:2] in _allowed_local


def block_network(attempts: list[str] | None = None) -> None:
    """이 프로세스의 인터넷(IPv4/IPv6) 연결 시도를 모두 막는다.

    오프라인 환경에서 라이브러리가 몰래 접속을 시도하면 타임아웃까지 멈추는 대신 즉시 실패하게 한다.
    `attempts` 리스트를 주면 시도한 주소를 기록한다 (테스트용). 로컬 IPC(AF_UNIX)와 allow_local()로 연 주소는 막지 않는다.
    """
    global _blocked
    if _blocked:
        return
    _blocked = True

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo

    def refuse(target: object) -> NetworkBlockedError:
        if attempts is not None:
            attempts.append(repr(target))
        # 라이브러리가 예외를 삼켜도 흔적이 남도록 항상 stderr에 기록한다 (오프라인 통합 테스트가 이 줄을 검사)
        print(f"[offline] 차단된 네트워크 연결 시도: {target!r}", file=sys.stderr, flush=True)
        return NetworkBlockedError(f"오프라인 모드: 네트워크 연결이 차단되었습니다 ({target!r})")

    def guarded_connect(self: socket.socket, address: object) -> None:
        if self.family in _INET_FAMILIES and not _is_allowed(address):
            raise refuse(address)
        original_connect(self, address)  # type: ignore[arg-type]

    def guarded_connect_ex(self: socket.socket, address: object) -> int:
        if self.family in _INET_FAMILIES and not _is_allowed(address):
            raise refuse(address)
        return original_connect_ex(self, address)  # type: ignore[arg-type]

    def guarded_getaddrinfo(host: object, port: object = None, *args: object, **kwargs: object) -> list:
        if _is_allowed((host, port)):
            return original_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type]
        raise refuse(host)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]


class ModelsNotFoundError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class ModelPaths:
    asr: Path
    diarization: Path


def resolve_model_dir(cli_value: str | os.PathLike[str] | None = None) -> Path:
    """--model-dir → $WAV2TXT_MODEL_DIR → ./models 순서로 모델 폴더를 정한다."""
    value = cli_value or os.environ.get(MODEL_DIR_ENV) or "models"
    return Path(value).expanduser().resolve()


def find_models(model_dir: Path) -> ModelPaths:
    """두 모델의 파일이 모두 있는지 확인한다. 없으면 무엇을 해야 하는지 알려주는 오류를 낸다.

    설정 파일만 보면 가중치 없이 복사하다 만 폴더를 멀쩡하다고 하고, 변환을 시작한 뒤에야 실패한다.
    """
    paths = ModelPaths(asr=model_dir / ASR_DIR_NAME, diarization=model_dir / DIARIZATION_DIR_NAME)
    required = [("받아쓰기 모델", paths.asr / f) for f in ASR_FILES]
    required += [("화자 분리 모델", paths.diarization / f) for f in DIARIZATION_FILES]
    missing = [f"  - {name}: {path}" for name, path in required if not path.is_file()]
    if missing:
        raise ModelsNotFoundError(
            "모델 파일을 찾을 수 없습니다.\n"
            + "\n".join(missing)
            + "\n오프라인 번들의 models 폴더를 --model-dir 또는 환경변수 "
            f"{MODEL_DIR_ENV}로 지정하세요.\n"
            "번들이 없다면 인터넷이 되는 컴퓨터에서 scripts/prepare_bundle.py로 먼저 만드세요."
        )
    return paths
