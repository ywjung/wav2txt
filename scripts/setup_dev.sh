#!/usr/bin/env bash
# [온라인] 다른 컴퓨터에서 개발을 이어 가려고 소스 압축을 푼 뒤 한 번 실행한다.
#
#   ./scripts/setup_dev.sh            # 패키지 설치 → 모델 받기 → 환경 점검 → 단위 테스트
#   ./scripts/setup_dev.sh --no-test  # 단위 테스트는 건너뛴다
#
# 필요한 것: 인터넷, uv(https://docs.astral.sh/uv/), Hugging Face 계정 토큰
#   - 모델 두 개는 Hugging Face에서 접근 동의가 필요할 수 있다. 각 모델 페이지에서 직접 동의한 계정으로
#     `uv run hf auth login` 하거나 HF_TOKEN 환경변수를 설정한다.
#   - 모델 버전은 models.lock.json에 고정되어 있어, 처음 개발한 컴퓨터와 같은 모델을 받는다.
#   - Linux에서 mp3·m4a를 넣으려면 ffmpeg를 따로 설치한다(없으면 WAV만 받음).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
for arg in "$@"; do
  case "$arg" in
    --no-test) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "알 수 없는 옵션: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n[setup] %s\n' "$*"; }
die() { printf '\n[setup] 오류: %s\n' "$*" >&2; exit 1; }

command -v uv >/dev/null 2>&1 || die "uv가 없습니다. 설치: curl -LsSf https://astral.sh/uv/install.sh | sh  (설치 뒤 새 터미널에서 다시 실행)"

say "1/4 파이썬 패키지 설치 (uv.lock 그대로)"
uv sync --frozen --all-groups  # 개발(pytest)·번들(pip)·평가(pyarrow) 도구 포함

if git rev-parse --git-dir >/dev/null 2>&1; then
  git config core.hooksPath .githooks  # push할 때마다 개인정보 검사 (scripts/check_private.py)
fi

say "2/4 모델 받기 → $ROOT/models"
if uv run python - <<'EOF'
import json, sys
from pathlib import Path
lock = json.loads(Path("models.lock.json").read_text(encoding="utf-8"))
have = Path("models/REVISIONS.json")
ok = have.is_file() and all(
    json.loads(have.read_text(encoding="utf-8")).get(k, {}).get("revision") == v["revision"] for k, v in lock.items()
)
sys.exit(0 if ok else 1)
EOF
then
  echo "models.lock.json과 같은 버전의 모델이 이미 있어 건너뜁니다."
else
  uv run python scripts/prepare_bundle.py --models-only --output . \
    || die "모델을 받지 못했습니다. Hugging Face 토큰(HF_TOKEN 또는 'uv run hf auth login')과 모델 접근 동의를 확인하세요."
fi

say "3/4 실행 환경 점검"
uv run wav2txt --doctor || die "환경 점검에서 문제가 나왔습니다 (위 내용 참고)"

if [ "$RUN_TESTS" = 1 ]; then
  say "4/4 단위 테스트"
  uv run pytest -q
else
  say "4/4 단위 테스트 건너뜀"
fi

say "준비 완료. 예: uv run wav2txt 녹음.mp3  ·  uv run wav2txt-ui  ·  uv run pytest -m integration -o addopts=\"\""
