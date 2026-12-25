#!/usr/bin/env bash
# [오프라인 전용] wav2txt 번들을 인터넷 없이 설치한다.
#
#   ./install_offline.sh [설치 폴더]        (기본: ~/wav2txt)
#   ./install_offline.sh --check            설치하지 않고 이 컴퓨터에 맞는 번들인지만 점검
#   PYTHON=/opt/homebrew/bin/python3.12 ./install_offline.sh   # 파이썬을 직접 지정할 때
#   WAV2TXT_ALLOW_CPU=1 ./install_offline.sh                   # NVIDIA GPU가 없는 Linux에 CUDA 번들을 CPU용으로 설치
#
# 하는 일: 플랫폼·파이썬·NVIDIA 드라이버·설치 폴더 점검 → 번들 손상 확인 → 가상환경 생성
#          → wheels 폴더에서만 패키지 설치(--no-index) → 모델 복사 → 실행 명령(bin/wav2txt, bin/wav2txt-ui) 생성
#          → 환경 점검(wav2txt --doctor)
set -euo pipefail

CHECK_ONLY=0
TARGET=""
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "[install] 알 수 없는 옵션: $arg (사용법: --help)" >&2; exit 2 ;;
    *) [ -z "$TARGET" ] || { echo "[install] 설치 폴더는 하나만 지정하세요: $TARGET, $arg" >&2; exit 2; }
       TARGET="$arg" ;;
  esac
done

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${TARGET:-$HOME/wav2txt}"
MARKER=".wav2txt-install"   # 이 스크립트로 설치한 폴더라는 표시
PYTHON="${PYTHON:-python3}"
REQUIRED_PY="$(cat "$BUNDLE/PYTHON_VERSION")"   # 번들을 만든 파이썬 major.minor (wheel 호환)

say() { printf '[install] %s\n' "$*"; }
die() { printf '[install] 오류: %s\n' "$*" >&2; exit 1; }
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }   # $1 >= $2

# GPU가 없을 때: 허용했으면 경고만, 터미널에서 설치 중이면 물어보고, 아니면 멈춘다
no_gpu() {
  if [ "${WAV2TXT_ALLOW_CPU:-}" = 1 ]; then say "주의: $1. CPU로 동작해 매우 느립니다."; return; fi
  if [ "$CHECK_ONLY" = 0 ] && [ -t 0 ]; then
    printf '[install] %s. CPU로 동작해 매우 느립니다. 그래도 설치할까요? [y/N] ' "$1"
    read -r answer
    case "$answer" in y|Y|yes) return ;; esac
  fi
  die "$1. GPU 없이 설치하려면 WAV2TXT_ALLOW_CPU=1 로 실행하세요."
}

# 1) 파이썬 버전 확인: wheel은 번들을 만든 파이썬 버전용이다
command -v "$PYTHON" >/dev/null || die "$PYTHON 을 찾을 수 없습니다. Python $REQUIRED_PY 를 설치하거나 PYTHON=경로 로 지정하세요."
HAVE_PY="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
[ "$HAVE_PY" = "$REQUIRED_PY" ] || die "이 번들은 Python $REQUIRED_PY 용입니다 (현재 $PYTHON = $HAVE_PY). PYTHON=python$REQUIRED_PY 처럼 지정하세요."

# 2) 플랫폼 확인: 번들은 만든 컴퓨터와 같은 OS·CPU 전용이다 (PLATFORM.json이 없는 예전 번들은 건너뜀)
if [ -f "$BUNDLE/PLATFORM.json" ]; then
  read -r B_OS B_MACHINE B_CUDA B_DRIVER < <("$PYTHON" -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d["os"], d["machine"], d.get("cuda") or "-", d.get("min_driver") or "-")' "$BUNDLE/PLATFORM.json")
  case "$(uname -s)" in Darwin) HOST_OS=darwin ;; Linux) HOST_OS=linux ;; *) HOST_OS="$(uname -s | tr '[:upper:]' '[:lower:]')" ;; esac
  HOST_MACHINE="$(uname -m)"
  [ "$HOST_OS/$HOST_MACHINE" = "$B_OS/$B_MACHINE" ] \
    || die "이 번들은 $B_OS/$B_MACHINE 용입니다 (이 컴퓨터: $HOST_OS/$HOST_MACHINE). 이 컴퓨터와 같은 종류의 컴퓨터에서 번들을 다시 만드세요."
  say "플랫폼: $HOST_OS/$HOST_MACHINE · Python $HAVE_PY"

  # 3) CUDA 번들이면 NVIDIA 드라이버 확인
  if [ "$B_CUDA" != "-" ]; then
    DRIVER=""
    if command -v nvidia-smi >/dev/null; then
      DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)"
    fi
    if [ -z "$DRIVER" ]; then
      no_gpu "NVIDIA 드라이버(nvidia-smi)를 찾지 못했습니다"
    elif [ "$B_DRIVER" != "-" ] && ! version_ge "$DRIVER" "$B_DRIVER"; then
      die "NVIDIA 드라이버 $DRIVER 은(는) 이 번들(CUDA $B_CUDA)에 너무 오래되었습니다. $B_DRIVER 이상으로 올리세요."
    else
      say "NVIDIA 드라이버 $DRIVER (CUDA $B_CUDA 번들${B_DRIVER:+, 필요: $B_DRIVER 이상})"
    fi
  fi
fi

if [ "$CHECK_ONLY" = 1 ]; then say "점검 통과: 이 컴퓨터에 설치할 수 있는 번들입니다"; exit 0; fi

# 4) 설치 폴더 확인: 아래에서 models 등을 지우고 새로 넣으므로, 전에 설치한 폴더가 아니면 겹치는 파일이 있을 때 멈춘다
if [ -d "$TARGET" ]; then
  [ ! "$TARGET" -ef "$BUNDLE" ] || die "번들 폴더 자체에는 설치할 수 없습니다. 다른 폴더를 지정하세요: $0 ~/wav2txt"
  # 표시를 남기지 않던 예전 설치는 실행 명령의 내용으로 알아본다
  if [ ! -e "$TARGET/$MARKER" ] && ! grep -qs WAV2TXT_MODEL_DIR "$TARGET/bin/wav2txt"; then
    for item in venv models licenses README.md bin/wav2txt bin/wav2txt-ui; do
      if [ -e "$TARGET/$item" ]; then
        die "wav2txt를 설치한 적이 없는 폴더에 이미 $item 이(가) 있습니다: $TARGET. 덮어쓰지 않도록 멈춥니다. 다른 폴더를 지정하세요."
      fi
    done
  fi
fi

# 5) 복사 중 손상 확인
say "번들 파일 확인 중 (모델이 커서 1분 정도 걸릴 수 있습니다)"
if command -v shasum >/dev/null; then SHA=(shasum -a 256 -c --quiet); else SHA=(sha256sum -c --quiet); fi
(cd "$BUNDLE" && "${SHA[@]}" MANIFEST.sha256) || die "번들 파일이 손상되었거나 빠졌습니다. 다시 복사하세요."

# 6) 가상환경과 패키지 (인터넷 사용 안 함: --no-index)
mkdir -p "$TARGET"
TARGET="$(cd "$TARGET" && pwd)"
: > "$TARGET/$MARKER"
say "가상환경 만드는 중: $TARGET/venv"
# --clear: 전에 설치한 가상환경 위에 그냥 만들면 옛 파이썬 링크가 남아, 파이썬 버전이 바뀐 번들을 설치할 수 없다
"$PYTHON" -m venv --clear "$TARGET/venv"
PIP=("$TARGET/venv/bin/python" -m pip --disable-pip-version-check --no-input)
say "패키지 설치 중 (wheels 폴더만 사용)"
# --force-reinstall: 같은 폴더에 새 번들을 다시 설치할 때, 버전 번호가 같으면(wav2txt 0.1.0, transformers x.y.z.dev0)
# pip이 이미 설치된 것으로 보고 조용히 건너뛰어 옛 코드가 남는다
"${PIP[@]}" install --quiet --force-reinstall --no-index --find-links "$BUNDLE/wheels" -r "$BUNDLE/requirements.lock.txt"
"${PIP[@]}" install --quiet --force-reinstall --no-index --no-deps "$BUNDLE"/wheels/wav2txt-*.whl

# 7) 모델과 라이선스 문서
say "모델 복사 중: $TARGET/models"
rm -rf "$TARGET/models"
cp -R "$BUNDLE/models" "$TARGET/models"
rm -rf "$TARGET/licenses"
cp -R "$BUNDLE/licenses" "$TARGET/licenses"
cp "$BUNDLE/README.md" "$TARGET/README.md"

# 8) 실행 명령: 모델 폴더를 지정해 두어 어디서 실행해도 동작하게 한다
mkdir -p "$TARGET/bin"
for cmd in wav2txt wav2txt-ui; do
  cat > "$TARGET/bin/$cmd" <<EOF
#!/usr/bin/env bash
export WAV2TXT_MODEL_DIR="\${WAV2TXT_MODEL_DIR:-$TARGET/models}"
exec "$TARGET/venv/bin/$cmd" "\$@"
EOF
  chmod +x "$TARGET/bin/$cmd"
done

# 9) 환경 점검: 장치·변환 도구·모델·오프라인 설정
say "환경 점검 (wav2txt --doctor)"
"$TARGET/bin/wav2txt" --doctor || say "주의: 환경 점검에서 문제가 나왔습니다 (위 내용 참고)"

say "완료"
say "  변환:    $TARGET/bin/wav2txt 회의.wav --num-speakers 2"
say "  테스트 UI: $TARGET/bin/wav2txt-ui"
say "  (PATH에 추가하려면: export PATH=\"$TARGET/bin:\$PATH\")"
