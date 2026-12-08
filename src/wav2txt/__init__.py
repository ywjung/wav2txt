"""WAV → 화자 분리된 TXT 변환 (오프라인 전용)."""

from wav2txt.offline import enforce_offline_env

# 패키지를 import하는 즉시 오프라인 설정을 적용한다.
# transformers / huggingface_hub / pyannote는 import 시점에 이 환경변수를 읽으므로 반드시 먼저 실행되어야 한다.
enforce_offline_env()

__version__ = "0.1.0"
