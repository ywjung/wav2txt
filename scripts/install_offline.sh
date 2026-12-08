#!/usr/bin/env bash
# [오프라인 전용] wav2txt 번들을 인터넷 없이 설치한다.
#
#   ./install_offline.sh [설치 폴더]        (기본: ~/wav2txt)
#   PYTHON=/opt/homebrew/bin/python3.12 ./install_offline.sh   # 파이썬을 직접 지정할 때
#
# 하는 일: 번들 손상 확인 → 가상환경 생성 → wheels 폴더에서만 패키지 설치(--no-index)
#          → 모델 복사 → 실행 명령(bin/wav2txt, bin/wav2txt-ui) 생성
set -euo pipefail

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$HOME/wav2txt}"
PYTHON="${PYTHON:-python3}"
REQUIRED_PY="$(cat "$BUNDLE/PYTHON_VERSION")"   # 번들을 만든 파이썬 major.minor (wheel 호환)

say() { printf '[install] %s\n' "$*"; }
die() { printf '[install] 오류: %s\n' "$*" >&2; exit 1; }

# 1) 파이썬 버전 확인: wheel은 번들을 만든 파이썬 버전용이다
command -v "$PYTHON" >/dev/null || die "$PYTHON 을 찾을 수 없습니다. Python $REQUIRED_PY 를 설치하거나 PYTHON=경로 로 지정하세요."
HAVE_PY="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
[ "$HAVE_PY" = "$REQUIRED_PY" ] || die "이 번들은 Python $REQUIRED_PY 용입니다 (현재 $PYTHON = $HAVE_PY). PYTHON=python$REQUIRED_PY 처럼 지정하세요."

# 2) 복사 중 손상 확인
say "번들 파일 확인 중 (모델이 커서 1분 정도 걸릴 수 있습니다)"
(cd "$BUNDLE" && shasum -a 256 -c --quiet MANIFEST.sha256) || die "번들 파일이 손상되었거나 빠졌습니다. 다시 복사하세요."

# 3) 가상환경과 패키지 (인터넷 사용 안 함: --no-index)
mkdir -p "$TARGET"
TARGET="$(cd "$TARGET" && pwd)"
say "가상환경 만드는 중: $TARGET/venv"
"$PYTHON" -m venv "$TARGET/venv"
PIP=("$TARGET/venv/bin/python" -m pip --disable-pip-version-check --no-input)
say "패키지 설치 중 (wheels 폴더만 사용)"
"${PIP[@]}" install --quiet --no-index --find-links "$BUNDLE/wheels" -r "$BUNDLE/requirements.lock.txt"
"${PIP[@]}" install --quiet --no-index --no-deps "$BUNDLE"/wheels/wav2txt-*.whl

# 4) 모델과 라이선스 문서
say "모델 복사 중: $TARGET/models"
rm -rf "$TARGET/models"
cp -R "$BUNDLE/models" "$TARGET/models"
rm -rf "$TARGET/licenses"
cp -R "$BUNDLE/licenses" "$TARGET/licenses"
cp "$BUNDLE/README.md" "$TARGET/README.md"

# 5) 실행 명령: 모델 폴더를 지정해 두어 어디서 실행해도 동작하게 한다
mkdir -p "$TARGET/bin"
for cmd in wav2txt wav2txt-ui; do
  cat > "$TARGET/bin/$cmd" <<EOF
#!/usr/bin/env bash
export WAV2TXT_MODEL_DIR="\${WAV2TXT_MODEL_DIR:-$TARGET/models}"
exec "$TARGET/venv/bin/$cmd" "\$@"
EOF
  chmod +x "$TARGET/bin/$cmd"
done

say "완료"
say "  변환:    $TARGET/bin/wav2txt 회의.wav --num-speakers 2"
say "  테스트 UI: $TARGET/bin/wav2txt-ui"
say "  (PATH에 추가하려면: export PATH=\"$TARGET/bin:\$PATH\")"
