# wav2txt

WAV 파일을 받아 **누가 언제 무슨 말을 했는지** 적힌 TXT 대본을 만듭니다. **인터넷 연결 없이** 동작합니다.

```
[00:00:02 - 00:00:22] 화자1: 미국 지질조사국 천문지질학팀 및 아리조나주 ...
[00:00:29 - 00:00:33] 화자2: 에어로스미스는 투어 콘서트에 남아 있는 공연들을 취소했다.
[00:00:39 - 00:00:49] 화자1: 미국 지질조사국 천문지질학팀 및 ...
```

- 받아쓰기: [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0), 단어별 시간 포함
- 화자 분리: [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) (CC BY 4.0)
- 단어마다 시간이 가장 많이 겹치는 화자를 붙이고, 같은 화자가 이어 말한 부분을 한 줄로 묶습니다.
- 대상 환경: Apple silicon Mac (MPS 가속). CPU에서도 동작합니다.

---

## 사용 흐름

인터넷이 되는 컴퓨터에서 **번들**을 한 번 만들고, 오프라인 컴퓨터에는 그 번들을 복사해 설치합니다.

```
[인터넷 되는 Mac]  prepare_bundle.py  →  wav2txt-bundle/  →  USB·내부망 복사  →  [오프라인 Mac]  install_offline.sh
```

### 1. 번들 만들기 (인터넷 되는 Mac, 처음 한 번)

준비물: [uv](https://docs.astral.sh/uv/), git, 오프라인 Mac과 **같은 파이썬 버전**(번들은 만든 버전 전용).

1. pyannote 모델 접근 조건에 동의합니다: https://huggingface.co/pyannote/speaker-diarization-community-1
   (회사가 관리하는 Hugging Face 계정 권장)
2. 같은 계정으로 로그인합니다. 토큰을 채팅이나 파일에 붙여넣지 말고 터미널에서 로그인하세요.

   ```bash
   hf auth login
   ```

3. 번들을 만듭니다. 모델 다운로드(약 4.3GB), 라이선스 점검, 패키지 수집을 한 번에 합니다.

   ```bash
   uv sync --group bundle
   uv run --group bundle python scripts/prepare_bundle.py --output wav2txt-bundle
   ```

   라이선스 점검에서 금지·판단 불가 항목이 나오면 번들을 만들지 않고 멈춥니다(아래 [라이선스](#라이선스) 참고).

### 2. 설치 (오프라인 Mac)

`wav2txt-bundle` 폴더를 통째로 복사한 뒤:

```bash
./wav2txt-bundle/install_offline.sh ~/wav2txt
```

파이썬 버전이 다르면 `PYTHON=/opt/homebrew/bin/python3.12 ./wav2txt-bundle/install_offline.sh` 처럼 지정합니다.
설치 스크립트는 번들 파일 손상 여부를 먼저 확인하고, 인터넷 없이(`pip --no-index`) 번들 안의 패키지만 설치합니다.

### 3. 실행

```bash
~/wav2txt/bin/wav2txt 회의.wav --num-speakers 2      # → 회의.txt
~/wav2txt/bin/wav2txt-ui                              # 브라우저 테스트 UI (http://127.0.0.1:7860)
```

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `-o, --output` | 입력파일명`.txt` | 출력 경로 |
| `--num-speakers` | 자동 | 화자 수를 알면 지정하세요. 자동 추정은 짧은 발화가 섞이면 화자를 합칠 수 있습니다 |
| `--min-speakers`, `--max-speakers` | 없음 | 화자 수 범위 |
| `--language` | `ko` | 받아쓰기 언어. `auto`는 자동 감지 |
| `--transcript-mode` | `verbatim` | `clean`이면 "음", "어" 같은 군말 제거 |
| `--device` | `auto` | `mps`(Apple silicon) / `cpu` / `cuda` |
| `--model-dir` | `$WAV2TXT_MODEL_DIR` 또는 `./models` | 모델 폴더 |

입력은 **WAV**(PCM 정수 또는 float, 모노·스테레오, 아무 샘플레이트)입니다. 다른 형식은 WAV로 바꿔서 넣어 주세요.

### 테스트 UI

`wav2txt-ui`를 실행하면 브라우저가 열립니다. 이 컴퓨터(127.0.0.1)에서만 접속됩니다.

- WAV 파일을 끌어다 놓고 언어·화자 수를 고른 뒤 **변환 시작**
- 화자별 타임라인, 오디오 플레이어, 대본 표시. **단어를 누르면 그 위치부터 재생**되고 재생 중인 단어가 노랗게 강조되어 단어 시간과 화자 배정을 귀로 확인할 수 있습니다
- TXT 복사·다운로드
- 모델은 서버를 켤 때 한 번만 불러오므로 두 번째 변환부터 빠릅니다
- 외부 라이브러리·CDN·웹 폰트를 쓰지 않습니다 (파이썬 표준 라이브러리 웹 서버 + HTML 한 장)

---

## 오프라인 동작 방식

`wav2txt`를 실행하면 다른 라이브러리를 불러오기 전에 아래를 강제로 적용합니다.

| 설정 | 막는 것 |
|------|---------|
| `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` | Hugging Face 접속 (모델 다운로드·버전 확인) |
| `HF_HUB_DISABLE_TELEMETRY=1` | HF 사용 통계 |
| `PYANNOTE_METRICS_ENABLED=0` | **pyannote 텔레메트리** — 기본값이 켜짐이며 오디오 길이·화자 수 등을 외부로 보냅니다 |
| 소켓 차단 | 그래도 외부 연결을 시도하면 기다리지 않고 즉시 실패시키고 `[offline] 차단된 네트워크 연결 시도`를 남깁니다 |

- 모델은 항상 로컬 폴더에서 불러오며, 실행 시 HF 토큰이 필요 없습니다.
- WAV는 scipy로 직접 읽어 배열로 넘기므로 ffmpeg가 필요 없습니다.

## 라이선스

회사 업무에 써도 문제가 없도록 다음 원칙을 따릅니다. 이 문서와 자동 점검은 **법률 자문이 아닙니다.**
사내 사용 전 `licenses/THIRD_PARTY_NOTICES.md`를 법무 또는 오픈소스 담당자에게 확인받으세요.

- **모델:** Cohere Transcribe 2.0 (Apache 2.0), pyannote community-1 (CC BY 4.0 — 출처 표시 필요, `licenses/NOTICE.md`)
- **패키지:** 번들을 만들 때 `scripts/check_licenses.py`가 실제 설치되는 모든 패키지(Apple silicon 기준 108개)의 메타데이터와 동봉 라이선스 파일 **전체**를 검사합니다.
  - 허용: MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0 등
  - 금지: GPL, AGPL, SSPL, 비상업(NC) 등 / 판단 불가: 정보 없음 → **번들 생성 중단**
  - 메타데이터는 허용형이어도 동봉 파일에 더 엄격한 라이선스가 보이면 엄격한 쪽으로 분류합니다.
- **사람이 검토한 예외** (`licenses/allowlist.toml`, 근거·검토 버전 기록. 버전이 바뀌면 다시 검토해야 통과):

  | 패키지 | 내용 | 판단 |
  |--------|------|------|
  | scipy | macOS wheel에 gfortran 런타임 동봉 (GPL-3 + GCC Runtime Library Exception, libquadmath LGPL-2.1) | 예외 조항으로 GPL 의무 없음, LGPL은 동적 링크 |
  | numpy | 공통 LICENSE에 OpenBLAS의 gfortran 런타임 고지 (Apple silicon wheel에는 미동봉) | 위와 같음 |
  | matplotlib, pillow | FreeType 동봉 (FTL 또는 GPL-2.0 이중 라이선스) | FTL 선택 |
  | setuptools | 내부에 LGPL-3 도구 동봉 | 실행에 쓰이지 않음 |

  LGPL 구성요소는 사내 사용에는 의무가 없고, **외부에 재배포할 때** 고지·소스 제공 의무가 생깁니다.
- **의존성에서 뺀 것:** soundfile(libsndfile, LGPL), soxr(LGPL), ffmpeg(빌드에 따라 GPL)
- **참고 — `kernels`:** 현재 transformers 개발 버전의 필수 의존성이라 함께 설치됩니다(Apache-2.0). 허브에서 연산 코드를
  내려받는 기능은 명시적으로 요청할 때만 동작하며 wav2txt는 쓰지 않습니다. 오프라인 설정과 소켓 차단으로도 막혀 있고,
  네트워크를 OS 수준에서 차단한 설치·실행 리허설에서 연결 시도가 없었습니다.

## 개발

```bash
uv sync
uv run pytest                                   # 단위 테스트 (모델 불필요)
uv run python scripts/prepare_bundle.py --models-only --output .   # ./models 에 모델 받기
uv run wav2txt-ui                               # 테스트 UI
uv run pytest -m integration -o addopts=""      # 실제 모델로 오프라인 통합 테스트
```

통합 테스트용 샘플(`samples/ko_aba.wav`)은 Cohere 모델 저장소에 있는 한국어 FLEURS 음성 두 개(CC BY 4.0)를
A→B→A 순서로 이어 붙여 만듭니다. 만드는 방법은 `claudedocs/implementation-plan.md`의 테스트 계획을 참고하세요.

### 구조

```
src/wav2txt/
  offline.py     네트워크 차단, 모델 경로 확인 (패키지 import 시 자동 적용)
  audio.py       WAV → 16kHz mono (scipy + torchaudio)
  transcribe.py  Cohere Transcribe 2.0 래퍼 (단어별 시간)
  diarize.py     pyannote community-1 래퍼 (exclusive 화자 구간)
  assign.py      단어 → 화자 배정, 병합, 화자 이름 붙이기
  render.py      TXT 생성
  pipeline.py    위 단계를 묶은 실행기 (CLI와 UI가 공유)
  cli.py         wav2txt 명령
  ui/            wav2txt-ui 테스트 서버와 화면
scripts/
  prepare_bundle.py   [온라인] 번들 만들기
  check_licenses.py   라이선스 점검, THIRD_PARTY_NOTICES 생성
  install_offline.sh  [오프라인] 번들 설치
licenses/             출처 표시(NOTICE.md), 검토 예외(allowlist.toml)
```

## 알려진 한계

- 화자 수를 자동으로 두면, 짧게 말한 화자를 다른 화자와 합칠 수 있습니다. 화자 수를 알면 지정하세요.
- 동시에 말하는 구간은 한 사람에게만 배정됩니다.
- 한국어 단어 시간 정확도는 모델 카드에서 공식 평가되지 않았습니다. 시험 샘플에서는 기준값과 약 0.06초 차이였습니다.
- 매우 긴 파일(1시간 이상)의 메모리 사용량은 아직 확인하지 않았습니다.
