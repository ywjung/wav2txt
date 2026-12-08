# wav2txt 구현 계획: WAV → 화자 분리된 TXT

작성일: 2026-12-08 · 개정: 오프라인 구동, 사내 사용 라이선스 요건 반영 · 상태: 구현 완료 (README.md가 최신 사용법)

## 1. 목표와 제약

WAV 파일 하나를 받아, 누가 언제 무슨 말을 했는지 적힌 TXT 파일을 만든다.

```bash
wav2txt meeting.wav -o meeting.txt --num-speakers 2
```

```
[00:00:01 - 00:00:05] 화자1: 안녕하세요, 오늘 회의 시작하겠습니다.
[00:00:05 - 00:00:09] 화자2: 네, 지난주 이슈부터 볼까요?
```

**필수 제약**
1. **오프라인 구동:** 실행하는 컴퓨터는 인터넷에 연결되어 있지 않다. 실행 중에는 어떤 네트워크 연결도 시도하지 않는다(모델 다운로드, 텔레메트리, 업데이트 확인 모두 포함).
2. **사내 사용 라이선스:** 회사 업무에 써도 문제가 없는 라이선스의 모델과 패키지만 쓴다. 출처 표시 의무는 번들에 포함해 지킨다.

범위에 넣지 않는 것: 실시간 스트리밍, 웹 UI, SRT/JSON 등 다른 출력 형식, 화자 실명 지정.

## 2. 방식 (A안: 받아쓰기 먼저, 화자는 나중에 붙이기)

```
WAV ─▶ scipy로 읽기 → torchaudio로 16kHz mono 변환 (ffmpeg·LGPL 라이브러리 불필요)
         ├─▶ Cohere Transcribe 2.0 (로컬 폴더) ─▶ 단어 목록 [(단어, 시작, 끝)]
         └─▶ pyannote community-1 (로컬 폴더) ─▶ 화자 구간 [(시작, 끝, 화자)]  ※ exclusive 출력
                       ▼
        단어마다 시간이 가장 많이 겹치는 화자 배정 → 같은 화자 연속 구간 병합 → TXT
```

B안(화자 구간을 먼저 자르고 구간별 받아쓰기)은 미리 만들지 않는다. 한국어 단어 시간 검증(5절 6단계)에서 부족하다고 나올 때만 바꾼다.

## 3. 오프라인 설계

### 3.1 두 단계로 나눈다

| 단계 | 어디서 | 무엇을 | 몇 번 |
|------|--------|--------|-------|
| **준비(prepare)** | 인터넷 되는 컴퓨터 | 모델 파일, 파이썬 패키지(wheel), 라이선스 문서를 모아 **오프라인 번들** 폴더를 만든다 | 처음 한 번, 버전 올릴 때 |
| **설치·실행** | 오프라인 컴퓨터 | 번들을 복사(USB, 내부망 등)해 인터넷 없이 설치하고 실행한다 | 매번 |

### 3.2 오프라인 번들 구성

```
wav2txt-bundle/
├── models/
│   ├── cohere-transcribe-2.0/              # HF 스냅샷 (약 4~5GB, bf16)
│   └── speaker-diarization-community-1/    # HF 스냅샷 (config.yaml + 하위 모델)
├── wheels/                                 # 대상 OS·CPU·파이썬 버전에 맞춘 모든 wheel
│   └── wav2txt-0.1.0-py3-none-any.whl, transformers-*.whl(커밋 고정), torch-*.whl, ...
├── requirements.lock.txt                   # 정확한 버전 고정 (uv.lock에서 생성)
├── licenses/
│   ├── THIRD_PARTY_NOTICES.md              # 패키지·모델별 라이선스와 출처 표시
│   └── models/                             # 모델 LICENSE / 카드 사본
├── install_offline.sh                      # 인터넷 없이 설치
└── MANIFEST.sha256                         # 복사 중 손상 확인용 해시
```

- `transformers`는 아직 GitHub main에만 Cohere Transcribe 2.0이 있으므로, 준비 단계에서 **특정 커밋으로 wheel을 직접 빌드**해 넣는다.
- 대상 컴퓨터의 OS·CPU·파이썬 버전과 맞는 wheel이어야 한다. 대상과 같은 종류의 컴퓨터에서 준비 단계를 실행하는 것을 기본으로 한다.
- 대상 컴퓨터에는 Python 3.11 이상이 미리 설치되어 있어야 한다(번들에 파이썬 자체는 넣지 않음).

### 3.3 실행 중 네트워크 차단

`wav2txt`는 다른 라이브러리를 불러오기 **전에** 아래 환경변수를 강제로 설정한다.

| 환경변수 | 값 | 막는 것 |
|----------|----|---------|
| `HF_HUB_OFFLINE` | `1` | Hugging Face 허브 접속 (모델 다운로드, 버전 확인) |
| `TRANSFORMERS_OFFLINE` | `1` | transformers의 원격 파일 조회 |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | HF 사용 통계 전송 |
| `PYANNOTE_METRICS_ENABLED` | `0` | **pyannote 텔레메트리.** 기본으로 켜져 있어 오디오 길이·화자 수 등을 `otel.pyannote.ai`로 보낸다. 오프라인에서는 연결 대기를 일으키고, 사내 데이터 보호 면에서도 꺼야 한다 |

그 밖의 규칙:
- 모델은 항상 **로컬 폴더 경로**로 불러온다(`from_pretrained(<폴더>, local_files_only=True)`, `Pipeline.from_pretrained(<폴더>)`). 허브 ID 문자열은 실행 코드에 쓰지 않는다.
- 모델 폴더 위치: `--model-dir` 옵션 → 환경변수 `WAV2TXT_MODEL_DIR` → 기본값 `./models` 순으로 찾는다. 파일이 없으면 "준비 단계에서 만든 번들의 models 폴더를 지정하라"는 오류를 낸다.
- **실행 시 HF 토큰은 필요 없다.** 토큰은 준비 단계에서 pyannote 모델을 내려받을 때만 쓴다.
- WAV는 `scipy.io.wavfile`로 직접 읽어 배열로 넘긴다(구현 중 soundfile·soxr은 LGPL이라 제외). pyannote에는 `{"waveform", "sample_rate"}` 형태로 넘겨 torchcodec/ffmpeg 파일 디코딩을 거치지 않는다. 따라서 **대상 컴퓨터에 ffmpeg를 설치할 필요가 없다.**
- transformers의 extra는 쓰지 않고 `torch`, `accelerate`를 직접 의존성으로 적는다. (구현 중 확인: `kernels`는 현재 transformers 개발 버전의 필수 의존성이라 설치되지만, 허브 다운로드는 요청할 때만 동작하고 오프라인 설정·소켓 차단으로 막힌다. OS 수준 네트워크 차단 리허설에서 연결 시도 없음)

### 3.4 오프라인 동작 검증

- **통합 테스트 `test_offline`:** 파이썬의 소켓 연결을 막은 상태에서 샘플 WAV로 전체 흐름을 실행한다. 어디서든 네트워크 연결을 시도하면 테스트가 실패한다.
- **실제 확인:** 가능하면 Wi-Fi를 끈 컴퓨터에서 번들 설치부터 실행까지 한 번 해 본다.

## 4. 라이선스 설계 (사내 사용)

### 4.1 모델

| 모델 | 라이선스 | 사내·상업적 사용 | 지켜야 할 것 |
|------|----------|------------------|--------------|
| `CohereLabs/cohere-transcribe-2.0` | Apache 2.0 (접근 승인 없음, 별도 이용 정책 없음) | 가능 | 라이선스 사본과 고지 유지 |
| `pyannote/speaker-diarization-community-1` | CC-BY-4.0 | 가능 | **출처 표시**(저작자, 라이선스, 링크). 내려받기 전에 HF에서 연락처 공유 조건에 동의해야 함 |

- pyannote의 유료 서비스(pyannoteAI precision-2)는 쓰지 않는다. `pyannoteai-sdk`는 pyannote.audio가 끌어오는 패키지지만 코드에서 부르지 않는다.
- community-1 카드에는 하위 모델(segmentation, WeSpeaker embedding, PLDA)이나 학습 데이터(VoxCeleb 등)의 라이선스가 따로 적혀 있지 않다. 배포 라이선스는 CC-BY-4.0 하나로 표시되어 있지만, **학습 데이터 출처는 회사 법무 확인을 권장**하는 남은 위험으로 둔다.
- pyannote 모델의 접근 조건 동의는 개인 계정이 아니라 **회사가 관리하는 HF 계정**으로 하는 것을 권장한다.

### 4.2 파이썬 패키지

- **허용:** MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0, Unlicense 등 허용형 라이선스
- **주의(사내 사용은 가능, 외부 재배포 시 의무 발생):** LGPL. 구현 결과 직접 의존성에서는 모두 제거했고, 간접 의존성에 동봉된 것(scipy의 libquadmath 등)은 `licenses/allowlist.toml`에 검토 근거와 함께 기록
- **금지:** GPL, AGPL, SSPL, 비상업 조건(CC-BY-NC 등), 라이선스 정보 없음
- **ffmpeg:** 실행에 필요 없도록 설계했으므로 번들에 넣지 않는다. Homebrew 등의 ffmpeg 빌드는 GPL일 수 있으므로 의존하지 않는다.

### 4.3 자동 라이선스 점검

`scripts/check_licenses.py`(외부 도구 없이 `importlib.metadata` 사용):
1. 설치된 모든 패키지의 라이선스 정보(License-Expression, License, classifier)를 읽는다.
2. 4.2의 규칙으로 허용 / 주의 / 금지 / 판단 불가로 나눈다.
3. **금지나 판단 불가가 하나라도 있으면 실패**한다. 사람이 확인한 예외는 `licenses/allowlist.toml`에 근거와 함께 적어야 통과한다.
4. 모델 2개를 포함한 `THIRD_PARTY_NOTICES.md`를 만든다.

준비 단계(번들 만들기)는 이 점검을 통과해야만 끝난다. 그래서 라이선스 문제가 있는 패키지가 번들에 들어가지 않는다.

> 참고: 이 점검은 패키지가 스스로 밝힌 라이선스 정보에 기반한다. 법률 자문을 대신하지 않으므로, 최종 사용 전에 생성된 `THIRD_PARTY_NOTICES.md`를 회사 법무나 오픈소스 담당자가 검토하는 것을 권장한다.

## 5. 프로젝트 구조

```
wav2txt/
├── pyproject.toml / uv.lock      # Python 3.11+, 버전 고정
├── .gitignore                    # .env, .venv, models/, wheels/, dist/, 입출력물 제외
├── .env.example                  # 준비 단계용 HF_TOKEN (실행 시에는 불필요)
├── README.md                     # 준비 → 복사 → 설치 → 실행 순서, 라이선스 안내
├── licenses/
│   ├── allowlist.toml            # 사람이 검토한 라이선스 예외 (근거 포함)
│   └── NOTICE.md                 # 모델 출처 표시 원문
├── scripts/
│   ├── prepare_bundle.py         # [온라인] 모델·wheel 수집, 라이선스 점검, 번들 생성
│   ├── check_licenses.py         # 라이선스 점검과 THIRD_PARTY_NOTICES 생성
│   └── install_offline.sh        # [오프라인] 번들에서 설치 (pip --no-index)
├── src/wav2txt/
│   ├── offline.py                # 네트워크 차단 환경변수 설정, 모델 경로 확인
│   ├── models.py                 # Word, Turn, Utterance 데이터클래스
│   ├── audio.py                  # WAV → 16kHz mono 배열
│   ├── transcribe.py             # Cohere 래퍼 (로컬 폴더만)
│   ├── diarize.py                # pyannote 래퍼 (로컬 폴더만, 텔레메트리 끔)
│   ├── assign.py                 # 단어 → 화자 배정, 병합 (순수 함수)
│   ├── render.py                 # TXT 생성 (순수 함수)
│   ├── device.py                 # cuda → mps → cpu
│   └── cli.py                    # 진입점. 맨 먼저 offline.py 적용
└── tests/
    ├── test_assign.py, test_render.py, test_audio.py, test_offline_env.py
    └── test_offline.py           # integration: 소켓 차단 상태로 전체 실행
```

## 6. 단계별 작업

| # | 작업 | 완료 기준 |
|---|------|-----------|
| 1 | **환경 구성:** pyproject(직접 의존성만, `torch` extra 제외), `.gitignore`, `uv.lock` | 이 Mac에서 `uv sync` 성공 |
| 2 | **순수 로직:** `models`, `assign`, `render` + 단위 테스트 | `pytest` 통과 |
| 3 | **오프라인 계층:** `offline.py` + 테스트 (환경변수가 라이브러리 import 전에 설정되는지) | `pytest` 통과 |
| 4 | **모델 래퍼:** `audio`, `device`, `transcribe`, `diarize` (로컬 폴더 경로만 받음) | 로컬 모델 폴더로 각각 결과 출력 |
| 5 | **준비 스크립트와 라이선스 점검:** `prepare_bundle.py`, `check_licenses.py`, `install_offline.sh` | 번들 생성, 라이선스 점검 통과, NOTICES 생성 |
| 6 | **한국어 단어 시간 검증:** 샘플 2~3개 | 화자 전환 근처 단어가 대부분 올바른 화자에 배정됨. 아니면 B안 결정 |
| 7 | **CLI 연결 + 오프라인 통합 테스트** | 소켓 차단 상태에서 `wav2txt sample.wav` 성공 |
| 8 | **번들 설치 리허설과 문서:** 새 가상환경에 번들로만 설치해 실행, README | README대로 따라 하면 인터넷 없이 실행됨 |

2·3단계와 4단계는 서로 독립이라 동시에 진행할 수 있다. 5단계부터는 앞 단계 결과가 필요하다.

## 7. 세부 규칙

**단어 → 화자 배정:** 단어 구간과 가장 많이 겹치는 화자. 겹침이 없으면 단어 중앙과 가장 가까운 화자 구간. 화자 구간이 없으면 전체를 `화자1`로.

**병합:** 화자가 바뀔 때마다 새 줄. 같은 화자의 연속 단어는 공백으로 잇는다.

**화자 이름:** `SPEAKER_00` 등을 처음 말한 순서대로 `화자1`, `화자2`로.

**TXT 형식:** `[HH:MM:SS - HH:MM:SS] 화자N: 텍스트`, UTF-8.

**CLI 옵션**

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `input` | (필수) | WAV 경로 |
| `-o, --output` | 입력 파일명 `.txt` | 출력 경로 |
| `--model-dir` | `$WAV2TXT_MODEL_DIR` 또는 `./models` | 번들의 models 폴더 |
| `--language` | `ko` | 받아쓰기 언어. `auto`면 자동 감지 |
| `--num-speakers` / `--min-speakers` / `--max-speakers` | 없음 | 화자 수 지정 |
| `--device` | `auto` | `cuda` / `mps` / `cpu` |
| `--transcript-mode` | `verbatim` | `clean`이면 군말 제거 |

## 8. 테스트 계획

- **단위 테스트 (모델 없이):** 배정 경계 사례(완전 포함, 경계 걸침, 겹침 없음, 구간 없음, 단어 없음), A-B-A 병합, 라벨 순서, 1시간 넘는 시간 형식, 스테레오·44.1kHz 입력, 네트워크 차단 환경변수 설정 순서, 모델 폴더 없을 때 오류 메시지
- **라이선스 점검 테스트:** 가짜 메타데이터로 허용 / 주의 / 금지 / 판단 불가 분류 확인
- **통합 테스트 (`-m integration`):** 소켓 차단 상태로 실제 모델 실행
- **테스트 샘플:** 한국어 2인 대화 WAV(1~5분)는 사용자가 준비한다

## 9. 위험 요소와 대응

| 위험 | 대응 |
|------|------|
| 한국어 단어 시간 정확도 미검증 | 6단계에서 확인, 부족하면 B안 |
| 대상 컴퓨터와 준비 컴퓨터의 OS·CPU가 다름 | 대상과 같은 종류에서 준비 단계 실행. 다르면 `--platform` 지정 다운로드 지원 |
| 라이브러리가 예상 못한 곳에서 네트워크 시도 | 환경변수 차단 + 소켓 차단 통합 테스트로 검출 |
| 학습 데이터 라이선스가 모델 카드에 명시되지 않음 | 법무 검토 권장 사항으로 README와 NOTICES에 표시 |
| transformers가 정식 릴리스 전 | 커밋 고정 wheel을 번들에 포함. 정식 릴리스 후 버전 고정으로 교체 |
| Mac(MPS)에서 느리거나 일부 연산 미지원 | `--device cpu`로 우회 |
| 동시에 말하는 구간 | exclusive 출력이라 한 명만 남음. README에 한계로 명시 |

## 10. 결정이 필요한 것

1. **오프라인 대상 컴퓨터:** OS(macOS / Linux / Windows), CPU(Apple silicon / x86_64), GPU 유무, 설치된 파이썬 버전
2. **준비 단계를 어디서 할지:** 이 Mac에서 해도 되는지 (대상이 Apple silicon Mac이면 가장 간단)
3. **pyannote 모델 접근 동의 계정:** 회사 계정으로 할 수 있는지
4. **테스트 샘플:** 한국어 다화자 WAV 제공 가능 여부

## 11. 구현 결과 (2026-12-08)

- 테스트 UI(`wav2txt-ui`)를 추가했다: 표준 라이브러리 HTTP 서버 + HTML 한 장, 127.0.0.1 전용.
- 라이선스 점검: Apple silicon 기준 설치 패키지 108개 중 허용 103개, 사람 검토 5개(scipy, numpy, matplotlib, pillow, setuptools), 금지·판단불가 0개.
- 시험 샘플 생성: Cohere 저장소 `tests/audio/ko_kr-1670__row_000138.wav`(화자 A, 25.8초)와 `ko_kr-1679__row_000071.wav`(화자 B, 10.0초)를
  0.7초 무음을 사이에 두고 A → B → A(앞 12초)로 이어 붙여 `samples/ko_aba.wav`(49.2초, 16kHz)로 저장.
- 결과: `--num-speakers 2`에서 화자 순서 정확, 단어 시간은 기준값과 약 0.06초 차이. 화자 수 자동 추정은 이 샘플에서 1명으로 합쳐짐.

## 12. 공개 시험 녹음 평가와 다크 모드 (2026-12-08)

- `scripts/fetch_test_audio.py`(온라인)로 AMI 실제 영어 회의 2개(CC BY 4.0, 화자 정답 pyannote/AMI-diarization-setup)와
  Zeroth-Korean 낭독 문장(CC BY 4.0)으로 합성한 한국어 2·3·4명 대화를 `samples/testsets/`에 만든다. 합성은 seed 고정으로 재현된다.
- `scripts/evaluate.py`(오프라인, 네트워크 차단 상태)로 DER(collar 0, 겹침 포함)·단어 화자 정확도·CER·RTF를 잰다.
- 결과: 한국어 DER 6~10%, 단어 화자 정확도 96~100%, CER 3.5~7.6%(숫자 표기 차이 포함). AMI DER 25~28%는 대부분
  말 겹침 구간 놓침(exclusive 배정 때문), 화자 혼동은 1~2%. RTF 약 0.03.
- 발견한 한계: 짧은 쉼 뒤 화자 전환 시 다음 화자의 첫 단어 몇 개가 앞 화자에게 붙는다.
- 테스트 UI에 다크 모드 추가: 색을 CSS `light-dark()` 변수로 통일, 시스템/라이트/다크 선택(localStorage 저장, 그리기 전 적용).

## 13. 화자 전환 경계 보정 (2026-12-08)

- 진단: 단어 시간과 화자 분리 경계는 서로 일치했다(정답 대비 둘 다 약 +0.4초, 정답 생성 시 무음 자르기 기준 차이로 추정).
  오류의 실체는 지연이 아니라, 쉼 뒤 새 화자의 첫 0.5~1.2초 구간을 화자 분리가 앞 화자로(말끝은 다음 화자로) 라벨링하는 것.
- 수정: `assign.smooth_speakers` — 문장(문장부호/0.5초 쉼) 머리·꼬리의 2초 이하 조각이 앞·다음 문장 화자와 같고,
  화자가 바뀌는 쪽에 0.3초 이상 쉼이 있고, 문장의 과반 화자와 다르면 과반 화자로 바꾼다. 문장 가운데 조각은 두지 않는다.
- 조건을 좁힌 과정: 문장 내 단순 다수결 → AMI에서 실제 끼어들기를 망침(고침 1/망침 5). 머리·꼬리+이웃 화자 조건 →
  EN2002a에서 쉼 없는 말 이어받기를 망침(고침 6/망침 15). 쉼 조건 추가(0.3초) → EN2002a 고침 3/망침 4, ES2004a 변화 없음.
- 결과(단어 화자 틀린 단어): ko-2spk 10→6, ko-4spk-noisy 17→11, ko-3spk 0→0, ami-ES2004a 13→13, ami-EN2002a 51→52.
  남은 한국어 오류는 문장 전체를 다른 화자로 본 화자 분리 혼동이라 이 방법으로는 고칠 수 없다.

## 14. 안정화와 사용성 개선 (2026-12-08)

- 긴 녹음 메모리: Cohere 프로세서는 35초 조각을 **한 배치로** 넣어 메모리가 길이에 비례했다
  (MPS 받아쓰기 10/30/60분 = 8.8/14.3/24.5GB). `transcribe.split_points`로 10분 창, 경계는 앞 10초 중 가장 조용한 0.1초 프레임.
  60분: 8.8GB·34.1초(통째 24.5GB·31.3초, 5분 창은 7.0GB·37.4초). 통째 대비 단어 96.6% 일치, 시간 차 중앙값 0ms,
  다른 단어가 경계에 몰리지 않음(237개 중 경계 ±5초 9개). 화자 분리는 60분까지 약 10.7GB로 거의 일정해 손대지 않았다.
- 진행률: 받아쓰기 창 번호, pyannote hook(segmentation/embeddings)으로 화자 분리 단계·퍼센트. CLI는 같은 단계 5초 간격으로만 로그.
- 단계별 시간: CLI 끝에 모델 불러오기·받아쓰기(TXT 변환)·화자 분리·합계. UI는 받아쓰기·화자 분리 칸을 나누고 녹음 대비 비율 표시.
- 입력 형식: WAV가 아니면 macOS `/usr/bin/afconvert`로 16kHz mono WAV 임시 파일을 만든다(배포물 아님, 네트워크 없음).
  m4a·mp3(스테레오 44.1kHz)·확장자 없는 파일·AIFF 확인. 깨진 파일은 읽을 수 없다는 오류, afconvert가 없으면 WAV만 받는다.
- 화자 이름 바꾸기(UI): 범례 클릭 → 이름 입력. 같은 이름이면 한 화자로 합치고 이어진 줄을 묶는다(서버 merge와 같은 규칙).
  이름을 안 바꾸면 서버 TXT를 그대로 쓴다. 초기화 시 이름도 지운다.
- 검증: 단위 88개·통합 1개 통과. 브라우저에서 시간 칸, 이름 바꾸기·Esc 취소·합치기·초기화, 확장된 파일 선택 형식 확인.

