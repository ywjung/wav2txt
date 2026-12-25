# 원격 NVIDIA GPU(vLLM) 연결 계획

작성: 2026-12-25 · 상태: 조사만 끝남, 코드 변경 없음 · 코드 위치는 커밋 `7f96b08` 기준

## 0. 방향

- **지금:** Mac 설치본을 그대로 쓴다.
- **나중:** 원격 NVIDIA GPU 서버의 vLLM에 연결해 **받아쓰기만** 맡긴다. 화자 분리, 용어 교정, 웹 화면은 계속 Mac에서 돈다.
- **Docker는 GPU 서버에서만 쓴다.** Mac의 프로그램은 컨테이너에 넣지 않는다(§1).

```text
[Mac] 녹음 → 10분 구간으로 나눔 ──(SSH 터널)──▶ [GPU 서버] vLLM 받아쓰기
[Mac] 구간 잇기 ◀──────── 글자 + 단어 시간 ────────┘
  └─▶ 화자 분리(Apple GPU) → 문장별 화자 확인 → 용어 교정 → 대본
```

[linux-cuda-plan.md](linux-cuda-plan.md)는 프로그램 전체를 Linux GPU 서버에 설치하는 계획이다. 이 문서는 받아쓰기만 서버에 맡기는 다른 길이다.
번들에 NVIDIA 라이브러리를 넣지 않으므로 그 문서 §5의 재배포 문제는 생기지 않는다. 서버에서 쓰는 이미지의 사용 조건은 따로 확인한다(§6).

## 1. Mac에서 Docker를 쓰지 않는 까닭

- Mac의 컨테이너에서는 Apple GPU(Metal)를 쓸 수 없다. Docker 공식 블로그가 그렇게 설명하고, Docker Desktop의 GPU 지원은 Windows(WSL 2)에만 있다.
- 이 Mac에서 컨테이너를 띄워 봐도 프로그램이 쓸 수 있는 GPU 장치가 없었다.
- 그래서 CPU로만 돌게 된다. Docker 없이 `--device cpu`로 한 번씩 재서 비교했다(M4 Max, 모델 불러오기 포함).

| 녹음 | GPU(MPS) | CPU | 차이 |
|---|---:|---:|---:|
| ko-3spk (한국어 4분) | 15.9초 | 123.9초 | 약 8배 |
| ko-4spk-noisy (한국어 5분) | 15.9초 | 196.8초 | 약 12배 |
| ami-ES2004a (영어 10분) | 17.9초 | 1,168.9초 | 약 65배 |

- 컨테이너 안의 속도는 재지 않았다.
- 10분 녹음은 CPU 받아쓰기만 959초가 걸렸다. 다른 두 녹음에 비해 유난히 느린데 원인은 찾지 못했으므로 참고로만 본다.

## 2. 서버 조건: 전용 이미지

**`vllm/vllm-openai:cohere-asr-v2` 이미지를 써야 한다.** 화자를 붙이려면 단어 시간이 필요한데, 일반 vLLM은 이 모델의 단어 시간을 주지 않는다.

| | 글자 | 단어 시간 | 근거 |
|---|---|---|---|
| 전용 이미지 | 됨 | 됨 (0.08초 단위) | `cohere-transcribe-2.0-vllm` 모델 페이지의 실행 명령과 요청 예시 |
| 일반 vLLM (main, 2026-12-25) | 됨 | 안 됨 | `cohere_asr.py`가 단어 시간용 가중치(`aux_ctc.*`)를 버리고 불러온다. `verbose_json` 지원 표시(`supports_segment_timestamp`)도 없어 요청이 거절된다 |

- 일반 vLLM의 단어 시간 지원은 RFC(vllm-project/vllm#66344)로 논의 중이다. **서버가 준비되면 이 조건부터 다시 확인한다.**
- 위 내용은 공개 문서와 코드를 읽은 것이고, 실제 서버에서 돌려 보지는 않았다.

그 밖의 조건:

- NVIDIA GPU가 있는 Linux. 이미지 크기는 x86_64 10.5GB, arm64 11.7GB(2026-12-06 판).
- 필요한 GPU 메모리와 드라이버 버전은 모델 페이지에 적혀 있지 않다. 서버에서 확인한다.
- 이미지와 모델(`CohereLabs/cohere-transcribe-2.0-vllm`, Apache-2.0)을 처음 한 번 받아야 한다. 인터넷이 없는 서버면 다른 컴퓨터에서 받아 옮긴다.
- 실행 명령의 `--trust-remote-code`는 모델 저장소의 코드를 실행한다. 이미지와 모델 버전을 고정해 쓴다.
- 실행 명령의 옵션은 동시 요청이 많은 경우에 맞춘 값이다. `--gpu-memory-utilization 0.9`는 GPU 메모리의 90%를 잡으므로, 다른 프로그램과 함께 쓰는 GPU면 낮춘다.
- 오디오 길이 제한: 기본 600초다. 프로그램은 10분 구간 앞뒤에 15초씩 겹쳐 최대 630초를 보내므로 `VLLM_MAX_AUDIO_DECODE_DURATION_S`를 늘려야 한다(모델 페이지의 명령은 4000).
- 파일 크기 제한: 기본 25MB다. 630초를 16kHz 16비트 WAV로 보내면 약 20MB라 기본값으로도 들어간다(모델 페이지의 명령은 700).

## 3. 요청과 응답

`POST /v1/audio/transcriptions` (multipart)

| 보내는 값 | 내용 |
|---|---|
| `file` | 16kHz mono 16비트 WAV |
| `model` | 서버의 `--served-model-name` (모델 페이지 예시: `cohere`) |
| `language` | `ko` 등. 자동 감지면 보내지 않는다 |
| `transcript_mode` | `verbatim` / `clean`. 지금 옵션과 이름이 같다 |
| `response_format` | `verbose_json` |
| `timestamp_granularities[]` | `word` |

받는 값: `text`, `words[]`(`word`, `start`, `end`, 초 단위). `words[]`를 지금의 `Word(text, start, end)`로 바꾸면 뒤 단계는 그대로 쓸 수 있다.
필드 이름은 일반 vLLM의 `protocol.py`에서 확인했다. 전용 이미지도 같은지는 서버에서 확인한다.

## 4. 프로그램에서 바꿀 것

| 바꿀 것 | 위치 | 내용 |
|---|---|---|
| 받아쓰기 | `pipeline.py` `Wav2TxtPipeline.load`, 새 모듈 | `Transcriber`와 같은 `transcribe()`를 가진 원격용 클래스를 넣는다. 호출하는 곳은 `run`과 `transcribe_chunk` 두 곳뿐이다. 구간 나누기(`split_points`)와 잇기(`join_windows`)는 그대로 쓴다 |
| 설정 | `cli.py` `build_parser`, `ui/server.py` `main` | 서버 주소 옵션과 환경 변수를 넣는다. 주소가 없으면 지금과 똑같이 동작한다. API 키를 쓰면 환경 변수로만 받는다(명령줄 인자는 프로세스 목록에 보인다) |
| 네트워크 차단 | `offline.py` `block_network` | 지정한 주소와 포트 하나만 열고 나머지는 계속 막는다. `connect`, `connect_ex`, `getaddrinfo` 세 곳을 함께 바꾼다 |
| 불러오기 | `ui/server.py` `preload`, `offline.py` `find_models` | 원격이면 받아쓰기 모델(4GB)을 올리지 않고 서버가 응답하는지 확인한다 |
| 오류·취소 | `ui/server.py` `_progress`, `_finish` | 취소는 구간 사이에서만 확인하므로, 응답 없는 서버에 붙들리지 않게 요청에 제한 시간을 둔다. 연결 실패를 알기 쉬운 문구로 보여 준다 |
| 실시간 받아쓰기 | `pipeline.py` `transcribe_chunk` | 최대 15초 조각을 하나씩 보낸다. 왕복 시간이 화면에 글이 나오는 시간에 더해진다 |
| 환경 점검 | `cli.py` `doctor` | 서버 주소, 연결 여부, 모델 이름을 보여 준다 |
| 안내 문구 | `ui/index.html`, `ui/help.html`, `README.md` | "오프라인 모드" 표시, "녹음과 대본은 이 컴퓨터 밖으로 나가지 않습니다"와 그 그림을 실제 상태에 맞게 바꾼다. 원격이면 서버 주소를 보여 준다 |
| 테스트 | `tests/` | 가짜 서버로 요청·응답·시간 초과·서버 꺼짐을 확인한다. 지정한 서버 외의 연결은 계속 막히는지도 확인한다 |
| 평가 | `scripts/evaluate.py` | 서버 주소 옵션을 넣어 같은 시험 녹음으로 Mac 결과와 비교한다 |

- HTTP 요청은 파이썬 표준 라이브러리로 할 수 있어 새 패키지가 필요 없다.
- 화자 분리, 용어 사전, 대본 형식은 바꾸지 않는다.

## 5. 정확도와 속도 예상

### 5.1 거친 단어 시간의 영향

지금은 단어 시간이 0.01초 단위이고 vLLM은 0.08초 단위다. 화자 구분이 단어 시간에 기대므로, Mac에서 `return_word_timestamp_logits=True`로
0.08초 단위를 흉내 내 공개 시험 녹음 8개(화자 수 자동)를 비교했다.

| 세트 | 단어 수 | 단어 화자 정확도: 0.01초 | 0.08초 |
|---|---:|---:|---:|
| ami-EN2002a | 1,789 | 97.88% | 97.87% |
| ami-ES2004a | 955 | 99.27% | 99.48% |
| ko-2spk | 229 | 100.00% | 100.00% |
| ko-3spk | 437 | 100.00% | 100.00% |
| ko-4spk-noisy | 532 | 97.93% | 97.93% |
| ko-long-4spk | 3,872 | 100.00% | 100.00% |
| vox-nfqjx | 2,497 | 99.56% | 99.72% |
| vox-udjij | 2,091 | 97.80% | 97.80% |
| **합계** | **12,402** | **99.09%** | **99.16%** |

- 한국어 4개 세트의 글자 오류율(3.5~7.6%)과 모든 세트의 DER은 같았다.
- 단어 시간 단위만 바꾼 시험이다. 긴 오디오를 나누는 방식과 계산 차이는 vLLM이 다를 수 있어 실제 서버에서 다시 잰다.
- 한국어 세트는 낭독 문장을 이어 붙인 합성 대화다.

### 5.2 속도

같은 8개 녹음(모두 88분)에서 받아쓰기는 93.8초, 화자 분리는 103.0초였다(M4 Max, 모델 불러오기 제외).
받아쓰기 시간이 0이 되어도 처리 시간은 절반 정도만 줄어든다. 즉 **빨라져도 최대 약 2배**이고, 전송 시간은 여기에 더해진다.
혼자 쓸 때보다 여러 명이 함께 쓰거나 GPU가 느린 컴퓨터에서 쓸 때 효과가 크다.

## 6. 정해야 할 것

| 정할 것 | 권장 | 까닭 |
|---|---|---|
| 접속 방식 | SSH 터널. 서버의 vLLM은 `127.0.0.1`에만 연다 | 녹음이 암호화되고 서버를 네트워크에 열지 않아도 된다. vLLM의 `--api-key`는 `/invocations` 등 일부 주소를 보호하지 못한다. 여러 명이 쓰면 HTTPS와 인증이 있는 리버스 프록시를 검토한다 |
| 서버가 꺼졌을 때 | Mac GPU로 대신 처리하고 화면에 알린다 | 같은 모델이라 결과가 비슷하고 작업이 멈추지 않는다. 대신 Mac에 받아쓰기 모델 4GB를 계속 둔다 |
| 회사 승인 | 시작하기 전에 확인 | 통화 녹음이 Mac 밖으로 나간다. 서버에 남는 기록과 임시 파일의 보관도 함께 확인한다. 전용 이미지에 든 NVIDIA 라이브러리 등의 사용 조건도 확인한다 |

## 7. 진행 순서

1. **서버 확인:** GPU 모델·메모리, 드라이버, 사내망 여부, 인터넷 연결 여부를 확인한다. §2의 전용 이미지 조건이 그대로인지 다시 본다.
2. **요청 한 번 시험:** 코드를 바꾸기 전에 한국어 시험 녹음(`ko-3spk`)을 `curl`로 보내 아래를 본다.
   - `words[]`가 오는지, 필드 이름이 §3과 같은지
   - **단어에 마침표·물음표가 붙어 오는지.** `assign.py`는 단어 끝의 문장부호(`SENTENCE_END`)로 문장을 나누고 문장마다 화자를 다시 확인한다.
     부호 없이 오면 `text`와 맞춰 되살리는 작업이 더 필요하다.
   - 10분 녹음에서 단어 시간이 끝까지 이어지는지(vLLM이 긴 오디오를 안에서 다시 나눈다)
3. **구현:** §4를 테스트부터 작성한다.
4. **평가:** `scripts/evaluate.py`로 9개 세트를 돌려 Mac 결과와 비교한다. 받아들이는 차이는 linux-cuda-plan.md §11.3의 제안(DER·단어 화자 ±1%p, CER ±0.5%p)을 따른다.
5. **문서:** 도움말, README, 구현 기록을 고친다.

2번에서 단어 시간이나 문장부호가 오지 않으면 3번으로 넘어가지 않고 방법을 다시 정한다.

## 8. 참고 자료 (2026-12-25 확인)

- 모델과 실행 명령: <https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm>
- vLLM 모델 코드: <https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/cohere_asr.py>
- vLLM 받아쓰기 API: <https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text.html>
- 단어 시간 지원 논의: <https://github.com/vllm-project/vllm/issues/66344>
- API 키가 보호하지 못하는 주소: <https://github.com/vllm-project/vllm/blob/main/docs/usage/security.md>
- Mac 컨테이너와 Metal: <https://www.docker.com/blog/docker-model-runner-vllm-metal-macos/>
- Docker Desktop의 GPU 지원: <https://docs.docker.com/desktop/features/gpu/>
