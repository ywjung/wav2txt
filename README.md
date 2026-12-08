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

입력은 **WAV**(PCM 정수 또는 float, 모노·스테레오, 아무 샘플레이트)입니다.
macOS에서는 **m4a(음성 메모)·mp3·aac·flac·aiff·caf**도 바로 넣을 수 있습니다. macOS에 들어 있는 `afconvert`로
임시 WAV를 만들어 읽습니다(내려받는 것 없음, 따로 설치할 것 없음). `afconvert`가 없는 환경에서는 WAV만 받습니다.

진행 상황과 단계별 소요 시간을 로그로 남깁니다. 긴 파일은 `받아쓰는 중 (3/6)`, `화자 분리 중 · 목소리 특징 추출 40%`처럼
진행률이 보이고(같은 단계는 5초에 한 번), 끝나면 `시간: 모델 불러오기 3.0초 · 받아쓰기(TXT 변환) 20.3초 · 화자 분리 34.0초 · 합계 58.5초`처럼 요약합니다.

**긴 녹음**: 받아쓰기는 10분 단위로 나눠 처리하고, 나누는 지점은 앞 10초 안에서 가장 조용한 곳을 고릅니다.
그래서 녹음이 길어져도 메모리가 늘지 않습니다(M4 Max 기준 60분 녹음 받아쓰기 GPU 메모리 최대 8.8GB, 나누지 않으면 24.5GB).
나눠도 결과는 거의 같습니다(60분 녹음에서 나누지 않은 결과와 단어 96.6% 일치, 단어 시간 차이 중앙값 0초).

### 테스트 UI

`wav2txt-ui`를 실행하면 브라우저가 열립니다. 이 컴퓨터(127.0.0.1)에서만 접속됩니다.

- 오디오 파일(WAV, macOS에서는 m4a·mp3 등도)을 끌어다 놓고 언어·화자 수를 고른 뒤 **변환 시작**. 변환 중에는 단계와 진행률이 표시됩니다
- 결과 위에 **받아쓰기(TXT 변환) 시간과 화자 분리 시간**을 따로 보여 줍니다(녹음 길이 대비 비율, 합계가 녹음보다 몇 배 빠른지)
- 화자별 타임라인, 오디오 플레이어, 대본 표시. **단어를 누르면 그 위치부터 재생**되고 재생 중인 단어가 노랗게 강조되어 단어 시간과 화자 배정을 귀로 확인할 수 있습니다
- **화자 이름 바꾸기**: 범례의 `화자1` 등을 눌러 이름을 입력하면(Enter 저장, Esc 취소) 대본·타임라인·TXT에 반영됩니다.
  두 화자에 **같은 이름**을 주면 한 사람으로 합쳐지고, 이어진 줄은 한 줄로 묶입니다(화자 분리가 한 사람을 둘로 나눈 경우)
- TXT 복사·다운로드 (바꾼 이름이 반영된 TXT)
- **시험 녹음에서 고르기**: 서버가 `samples/testsets/`(공개 시험 녹음, 아래 "공개 시험 녹음으로 정확도 재기")를 찾으면
  파일 칸 아래 목록에서 바로 고를 수 있습니다. 세트의 언어(AMI는 영어)로 자동으로 맞추고 정답 화자 수를 보여 줍니다.
  다른 폴더는 `wav2txt-ui --testsets 폴더` 또는 환경변수 `WAV2TXT_TESTSETS_DIR`로 지정합니다. 폴더가 없으면 목록이 나타나지 않습니다
- **초기화**: 파일·시험 녹음 선택·옵션·결과·재생·바꾼 화자 이름을 처음 상태로 되돌립니다(변환 중에는 비활성)
- 오른쪽 위 **테마**에서 시스템 설정 / 라이트 / 다크를 고를 수 있습니다 (선택은 브라우저에 저장)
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
- WAV는 scipy로 직접 읽어 배열로 넘기므로 ffmpeg가 필요 없습니다. 다른 형식은 macOS 기본 도구 `afconvert`를 로컬에서 실행해 바꿉니다.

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

### 공개 시험 녹음으로 정확도 재기

인터넷에서 정답(화자 구간, 문장)이 있는 공개 녹음을 받아 `samples/testsets/`에 만들고, 오프라인으로 정확도를 잽니다.
개발용이라 `eval` 의존성 그룹(pyarrow)을 쓰며 오프라인 번들에는 들어가지 않습니다.

```bash
uv run --group eval python scripts/fetch_test_audio.py   # [온라인] 약 170MB 받기
uv run --group eval python scripts/evaluate.py           # [오프라인] samples/testsets/REPORT.md 생성
```

| 세트 | 내용 | 출처 (모두 CC BY 4.0) |
|---|---|---|
| `ami-ES2004a` | 영어 실제 회의(역할극), 4명, 앞 10분 | AMI Meeting Corpus |
| `ami-EN2002a` | 영어 실제 회의(자유 토론), 4명, 말 겹침 많음, 앞 10분 | AMI Meeting Corpus |
| `ko-2spk` / `ko-3spk` | 한국어 2명·3명 대화, 깨끗한 음질 | Zeroth-Korean 낭독 문장을 이어 붙여 합성 |
| `ko-4spk-noisy` | 한국어 4명 대화, 짧은 말 겹침 + 잡음(SNR 15dB) | 〃 |

상업적 이용이 가능한 한국어 실제 회의 녹음(화자 정답 포함)은 찾지 못해, 한국어는 실제 사람 10명의 낭독 문장으로 대화를 합성했습니다.
실제 회의의 말투·말 겹침·원거리 마이크는 AMI(영어)로 확인합니다.

2026-12-08 결과 (Apple silicon, MPS):

| 세트 | 화자(추정/정답) | DER | 단어 화자 정확도 | CER | 처리 속도 |
|---|---:|---:|---:|---:|---:|
| ami-ES2004a | 5/4 (지정 시 4/4) | 25.4% (24.7%) | 98.6% (99.4%) | - | 10분 → 약 19초 |
| ami-EN2002a | 4/4 | 28.3% | 97.1% | - | 10분 → 약 20초 |
| ko-2spk | 2/2 | 9.0% | 97.4% | 5.7% | 2분 → 약 4초 |
| ko-3spk | 3/3 | 6.1% | 100.0% | 3.5% | 4분 → 약 8초 |
| ko-4spk-noisy | 4/4 | 9.7% | 97.9% | 7.6% | 5분 → 약 11초 |

- AMI의 DER은 대부분 "놓침"(21~25%)입니다. 이 회의들은 말의 15~24%가 겹치는데, TXT에는 한 시점에 한 사람만 적으므로 겹친 두 번째 목소리가 놓침으로 계산됩니다. 화자 혼동 자체는 1~2%입니다.
- 한국어 CER의 상당 부분은 표기 차이입니다(정답 "이천 육 년" ↔ 결과 "2006년").
- 화자 분리 모델은 쉼 뒤에 화자가 바뀌면 새 화자의 첫 0.5~1초를 앞 화자로(또는 말끝을 다음 화자로) 붙이곤 합니다.
  TXT를 만들 때 이 모양의 조각을 문장 단위로 바로잡습니다(아래 "화자 전환 경계 보정"). 보정으로 한국어 세트의 화자 틀린 단어가
  10→6개(2명), 17→11개(4명)로 줄었고, 실제 영어 회의에서는 거의 변화가 없었습니다(51→52개, 13→13개).
  남은 오류는 한 문장 전체를 다른 화자로 본 화자 분리 자체의 혼동입니다.

#### 화자 전환 경계 보정

`assign.smooth_speakers`가 단어마다 화자를 붙인 뒤 문장(문장부호 또는 0.5초 이상 쉼으로 구분) 안에서 다음 경우만 고칩니다.

- 문장 **머리**의 2초 이하 조각이 **앞 문장 화자**와 같고, 그 앞에 0.3초 이상 쉼이 있으며, 문장의 주 화자(단어 시간 과반)와 다를 때
- 문장 **꼬리**의 2초 이하 조각이 **다음 문장 화자**와 같고, 그 뒤에 0.3초 이상 쉼이 있으며, 주 화자와 다를 때

문장 가운데 끼어든 말(맞장구 등)과 쉼 없이 이어받은 말은 실제일 수 있어 건드리지 않습니다.
기준값은 `assign.py` 맨 위 상수(`PHRASE_PAUSE`, `MAX_FRAGMENT`, `BOUNDARY_GAP`)입니다.
TXT와 대본만 보정하며, 테스트 UI의 타임라인은 화자 분리 결과를 그대로 보여 줍니다.

통합 테스트용 샘플(`samples/ko_aba.wav`)은 Cohere 모델 저장소에 있는 한국어 FLEURS 음성 두 개(CC BY 4.0)를
A→B→A 순서로 이어 붙여 만듭니다. 만드는 방법은 `claudedocs/implementation-plan.md`의 테스트 계획을 참고하세요.

### 구조

```
src/wav2txt/
  offline.py     네트워크 차단, 모델 경로 확인 (패키지 import 시 자동 적용)
  audio.py       WAV(그 밖의 형식은 afconvert로 변환) → 16kHz mono (scipy + torchaudio)
  transcribe.py  Cohere Transcribe 2.0 래퍼 (단어별 시간, 10분 단위 분할)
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
  fetch_test_audio.py [온라인·개발용] 공개 시험 녹음 받기 → samples/testsets/
  evaluate.py         [오프라인·개발용] DER·단어 화자 정확도·CER 측정
licenses/             출처 표시(NOTICE.md), 검토 예외(allowlist.toml)
```

## 알려진 한계

- 화자 수를 자동으로 두면, 짧게 말한 화자를 다른 화자와 합칠 수 있습니다. 화자 수를 알면 지정하세요.
- 동시에 말하는 구간은 한 사람에게만 배정됩니다. 말 겹침이 많은 회의(AMI)에서는 겹친 말의 상당 부분이 TXT에서 빠집니다.
- 화자 전환 경계 보정은 문장부호와 쉼에 의존합니다. 다른 사람이 쉼 없이 말을 끝맺어 주는 경우 등은 고치지 못하거나 드물게 잘못 고칠 수 있습니다.
- 한국어 단어 시간 정확도는 모델 카드에서 공식 평가되지 않았습니다. 시험 샘플에서는 기준값과 약 0.06초 차이였습니다.
- 긴 파일의 메모리(M4 Max, MPS 기준 측정): 받아쓰기는 10분 단위라 길이와 상관없이 최대 약 8.8GB, 화자 분리는 60분까지 약 10.7GB로
  거의 늘지 않았습니다(60분 녹음 처리 약 2분). 모델 자체가 약 5GB를 쓰므로 메모리 16GB 이하 Mac에서는 확인이 필요합니다.
- 10분 단위로 나눈 지점에서 드물게 단어가 빠지거나 겹칠 수 있습니다(가장 조용한 곳에서 자르지만, 쉼 없이 이어지는 말에서는 피할 수 없음).
