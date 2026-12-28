# Linux + CUDA 지원과 실행 환경 자동 인식 계획

작성: 2026-12-10 · 상태: 1~3단계 구현 완료(이 Mac에서 확인), 4~6단계 남음 · 4~5단계 세부 계획은 §11

> 2026-12-28: 모델 없이 도는 테스트는 GitHub의 Linux(GPU 없음)에서도 push할 때마다 돌고, 커밋 `6e6d2f3`에서 676개가 통과했다(7개 건너뜀).
> 실제 모델과 NVIDIA GPU로는 아직 돌려 보지 않았다. §1은 이 계획을 쓸 때(2026-12-10)의 상태다.

## 0. 목표와 범위

- 같은 코드가 **Apple silicon Mac(MPS)** 과 **Linux + NVIDIA GPU(CUDA)** 서버에서 모두 동작한다.
- 프로그램이 **돌고 있는 컴퓨터를 스스로 알아보고**(OS, GPU 종류, GPU 메모리, 지원 정밀도, 변환 도구) 알맞은 설정을 고른다.
  사용자는 `--device` 같은 옵션을 몰라도 된다.
- 설치 스크립트도 대상 컴퓨터를 알아보고, 맞지 않는 번들이면 설치 전에 이유를 알려 준다.
- 오프라인·라이선스 조건은 그대로 지킨다.
- 범위 밖: Windows, AMD GPU(ROCm), FP8 등 GPU 전용 가속, 여러 GPU에 나눠 돌리기.

> "서버 자동 인식"을 **실행 환경 자동 인식**으로 해석했다. Mac에서 같은 네트워크의 GPU 서버를 찾아 붙는 기능을
> 뜻했다면 §7의 선택지 C로 따로 다룬다.

## 1. 현재 상태 (2026-12-10 코드 기준)

| 항목 | 상태 | 위치 |
|---|---|---|
| 장치 선택 | 이미 `cuda → mps → cpu` 순서로 고른다 | `src/wav2txt/device.py` |
| 정밀도 | GPU면 무조건 bf16. 오래된 GPU(Turing T4, Volta V100 등)는 bf16을 지원하지 않는다 | `device.py:model_dtype` |
| GPU 캐시 반환 | 10분 구간마다 MPS에서만 반환한다 | `transcribe.py:131` |
| 화자 분리 고정 길이 묶음 | MPS 재컴파일 회피용. CUDA에서도 해롭지 않다 | `diarize.py:233` |
| WAV 외 형식 | macOS `afconvert`만 쓴다. Linux에서는 WAV만 받는다 | `audio.py` |
| 번들 | 만든 컴퓨터와 같은 OS·CPU·Python 전용. 지금은 macOS arm64 번들만 있다 | `scripts/prepare_bundle.py` |
| 설치 | Python 버전만 확인하고 OS·GPU·드라이버는 확인하지 않는다 | `scripts/install_offline.sh` |
| 라이선스 예외 | macOS arm64 wheel 기준으로만 검토했다 | `licenses/allowlist.toml` |
| 웹 UI | 기본 127.0.0.1에만 열린다. `--host`는 있지만 인증이 없다 | `ui/server.py` |
| 시험 녹음 준비 | FLAC 변환에 `afconvert`를 써서 macOS 전용이다 | `scripts/fetch_test_audio.py` |

모델 크기: 받아쓰기 모델의 가중치가 4.0GB(bf16)이고, 화자 분리는 31MB다. 이 개발 Mac에는 NVIDIA GPU가 없어서,
CUDA 동작 확인(§6)은 실제 Linux 서버에서만 할 수 있다.

## 2. 실행 환경 자동 인식

### 2.1 새 모듈 `src/wav2txt/runtime.py` (`device.py` 흡수)

시작할 때 한 번 `detect_runtime()`을 불러 아래를 채운 `RuntimeInfo`를 만든다.

| 항목 | 알아내는 방법 |
|---|---|
| OS·CPU | `sys.platform`, `platform.machine()` |
| 장치 | CUDA가 있으면, 남은 메모리가 가장 많은 GPU를 고른다(`torch.cuda.mem_get_info`). `CUDA_VISIBLE_DEVICES`는 존중한다. 없으면 MPS, 그다음 CPU |
| GPU 이름·메모리 | `torch.cuda.get_device_properties` |
| bf16 지원 | `torch.cuda.is_bf16_supported()` |
| 드라이버·CUDA 버전 | `torch.version.cuda`. 드라이버 버전은 `nvidia-smi`가 있으면 거기서 읽고, 없으면 비운다 |
| 오디오 변환 도구 | `afconvert` → `ffmpeg` 순서로 찾는다 (§3) |

### 2.2 알아낸 값으로 정하는 것

- **정밀도:** bf16을 지원하면 bf16, 아니면 fp32를 쓴다. fp16은 넘침(overflow) 위험이 있어 측정 전에는 쓰지 않는다.
- **캐시 반환:** `release_cache(device)` 하나로 MPS와 CUDA를 모두 처리한다.
- **메모리 점검:**
  - 모델을 올린 뒤 남은 GPU 메모리가 10분 구간 처리에 필요한 양(§6에서 측정)보다 적으면 구간 길이를 줄인다.
  - 그래도 모자라면 시작할 때 분명한 오류를 낸다.
- **사용자 지정 우선:** `--device`와 환경 변수로 정하면 자동 인식보다 우선한다.

### 2.3 보여 주기

- 시작 로그에 한 줄을 남긴다. 예: `장치: CUDA 0 (NVIDIA L40S, 48GB, bf16) · 변환: ffmpeg`
- 새 명령 `wav2txt --doctor`는 인식 결과와 모델 위치·버전, 오프라인 설정 상태를 출력하고 끝낸다. 설치 직후 확인용이다.
- 웹 UI의 모델 정보(`model_info`)에도 장치 정보를 넣어 화면에서 볼 수 있게 한다.

## 3. Linux에서 WAV가 아닌 파일 받기

| 선택지 | 내용 | 라이선스 |
|---|---|---|
| A. WAV만 받기 | 지금 동작 그대로 | 문제 없음 |
| **B. 시스템 ffmpeg 사용 (권장)** | 서버에 `ffmpeg`가 깔려 있으면 외부 프로그램으로 불러 16kHz mono WAV로 바꾼다. 없으면 A와 같다 | 번들에 넣지 않고 서버에 이미 있는 프로그램을 부를 뿐이다. 그래도 사내 확인을 권장한다 |
| C. PyAV 등 동봉 | 번들 안에서 처리 | 동봉되는 FFmpeg가 LGPL이라 현재 기준에 맞지 않는다 |

- B로 할 경우 변환 순서는 `afconvert → ffmpeg → WAV만`이다.
- 안내 문구에 어떤 도구가 쓰였는지 보여 준다.
- `fetch_test_audio.py`도 같은 함수를 쓰게 바꿔 Linux에서 시험 녹음을 만들 수 있게 한다.
  다른 길은 Mac에서 만든 `samples/testsets`를 복사해 오는 것이다.

## 4. 번들과 설치

### 4.1 플랫폼별 번들

- 이름에 플랫폼을 붙인다. 예: `wav2txt-bundle-macos-arm64-py3.12`, `wav2txt-bundle-linux-x86_64-cu12-py3.12`
  - CUDA 버전은 `uv.lock`에 고정된 torch wheel의 값을 그대로 적는다. 아직 확인하지 않았다.
- 번들에 `PLATFORM.json`을 넣는다. 내용: OS, CPU, Python, torch, CUDA 버전, 필요한 최소 드라이버 버전.
- **만드는 곳:** 인터넷이 되는 Linux x86_64 컴퓨터에서 `prepare_bundle.py`를 실행한다(권장).
  - Mac에서 `pip download --platform`으로 Linux wheel을 받는 방법도 있다. 하지만 라이선스 점검이 설치된 패키지를 보는 구조라서 이 방법으로는 점검할 수 없다. 첫 단계에서는 쓰지 않는다.
- **크기:** Linux CUDA용 torch는 NVIDIA 라이브러리 wheel(cuBLAS, cuDNN 등)을 함께 받는다. 그래서 번들이 Mac보다 수 GB 커진다. 실제 크기는 만들어서 잰다.

### 4.2 `install_offline.sh` 사전 점검

설치 전에 아래를 확인하고, 하나라도 맞지 않으면 무엇이 왜 다른지 알려 주고 멈춘다.

1. `uname -s` / `uname -m` ↔ 번들의 OS·CPU
2. Python 버전 ↔ 번들 (지금도 함)
3. Linux CUDA 번들이면 `nvidia-smi`가 있는지와 드라이버 버전 ≥ 번들이 요구하는 최소 버전
   - GPU가 없으면 "CPU로 동작하며 매우 느림"이라고 경고만 하고 계속 진행할지 묻는다.
4. 설치가 끝나면 `wav2txt --doctor`를 실행해 결과를 보여 준다.

- 선택: 지난번 논의한 **Python 동봉**을 함께 하면 2번 요구 자체가 사라진다.
  - python-build-standalone 등을 쓰고, 그 라이선스는 따로 검토한다.
  - 별도 단계로 미뤄도 된다.

## 5. 라이선스 (사내 확인이 필요한 결정 사항)

- **NVIDIA 라이브러리 wheel (`nvidia-*`):** NVIDIA 독점 라이선스라 `check_licenses.py`가 금지 또는 판단 불가로 분류해 번들 생성을 멈출 것이다.
  - CUDA 런타임 재배포 조건을 법무·오픈소스 담당이 확인한 뒤 `allowlist.toml`에 패키지별 근거를 적어야 한다.
  - 승인이 나지 않으면 CUDA 번들은 만들 수 없다. 이것이 계획 전체의 전제 조건이다.
- **triton:** torch가 Linux에서 함께 설치한다(MIT로 알고 있으며, 점검 결과로 확인한다).
- **scipy·numpy 등:** Linux wheel은 동봉 런타임 라이브러리가 macOS와 다르다(OpenBLAS, libgfortran 등). Linux 기준으로 다시 검토해 allowlist에 플랫폼별 검토 기록을 남긴다.
- **allowlist 구조:** 검토 기준 플랫폼을 항목마다 적을 수 있게 바꾼다. 지금은 파일 머리에 macOS arm64 하나만 적혀 있다.

## 6. 정확도·속도·메모리 검증 (Linux GPU 서버에서)

1. 단위 테스트 전체를 실행하고, 실제 모델 통합 테스트(`pytest -m integration`)를 돌린다.
2. `scripts/evaluate.py`로 9개 세트를 평가해 Mac 결과와 비교한다.
   - 기준: DER, 단어 화자 정확도, CER이 Mac과 비슷한 범위인지 본다.
   - `Fa`, 분석 간격, 동시 발화 기준은 MPS에서 맞춘 값이다. 계산 차이로 점수가 조금 다를 수 있다.
   - 차이가 크면 원인을 따로 조사한다. 설정은 장치마다 나누지 않는 것이 목표다.
3. 속도: 35분, 93분, 112분 녹음의 처리 시간과 실시간 대비 배율을 잰다.
4. 메모리: 10분 구간 처리 중 최대 GPU 메모리를 재서 §2.2의 필요량 기준으로 쓴다.
5. 오프라인 확인: 네트워크를 막은 상태에서 설치와 실행을 해 보고, 연결 시도가 없는지 본다(Mac에서 한 방식 그대로).

## 7. 서버에서 웹 UI 쓰기

Linux 서버는 보통 화면이 없어, 사용자는 자기 PC 브라우저로 접속한다. 지금 웹 UI에는 인증이 없다.

| 선택지 | 내용 |
|---|---|
| **A. SSH 터널 (권장, 코드 변경 없음)** | 서버는 127.0.0.1로 그대로 둔다. 사용자는 `ssh -L 7860:127.0.0.1:7860 서버`로 접속한다. README에 안내한다 |
| B. 내부망에 열기 + 접속 토큰 | `--host 0.0.0.0`일 때 실행할 때마다 무작위 토큰을 만든다. 토큰이 붙은 주소로만 접속된다. 여러 사람이 쓰면 대기열이 공유된다는 점을 안내한다 |
| C. Mac에서 서버 자동 찾기 | 같은 네트워크의 wav2txt 서버를 mDNS 등으로 찾아 붙는다. 인증·암호화가 함께 필요해 범위가 크다. 필요하면 별도 계획으로 뺀다 |

## 8. 단계와 완료 조건

| 단계 | 할 일 | 하는 곳 | 완료 조건 |
|---|---|---|---|
| 1 | `runtime.py` 자동 인식, 정밀도·캐시·메모리 점검, `--doctor`, UI 표시 | Mac | GPU를 흉내 낸 단위 테스트 통과. Mac에서 결과가 지금과 같다 |
| 2 | ffmpeg 변환 경로(§3 B), `fetch_test_audio.py` 공용화 | Mac | ffmpeg 있음/없음 두 경우 테스트 통과 |
| 3 | 플랫폼별 번들 이름·`PLATFORM.json`, 설치 사전 점검 | Mac (스크립트 작성) | 잘못된 플랫폼 번들을 넣으면 설치 전에 멈춘다 |
| 4 | Linux 번들 생성과 라이선스 검토 | 인터넷 되는 Linux | 라이선스 점검 통과. 사내 승인 기록 |
| 5 | 설치·정확도·속도·메모리·오프라인 검증(§6) | Linux GPU 서버 | 평가 점수가 Mac과 비슷한 범위. 연결 시도 없음 |
| 6 | 웹 UI 접속 방식(§7) 적용, README·구현 기록 정리 | 둘 다 | README만 보고 Linux 설치·실행 가능 |

1~3단계는 이 Mac에서 할 수 있다. 4~5단계는 Linux 컴퓨터 접근(SSH 등)이 있어야 한다.

## 9. 정해야 할 것

1. 대상 서버 사양: GPU 모델과 메모리, NVIDIA 드라이버 버전, 배포판(glibc 버전), CPU(x86_64 / aarch64), 설치된 Python 버전
2. Linux 번들을 만들 인터넷 되는 Linux 컴퓨터가 있는지
3. NVIDIA CUDA 라이브러리 재배포의 사내 승인 (§5)
4. Linux에서 WAV 외 형식 처리 방식 (§3)
5. 웹 UI 접속 방식 (§7)
6. "서버 자동 인식"이 실행 환경 인식(이 계획)인지, Mac에서 GPU 서버를 찾아 붙는 것(§7 C)인지

## 10. 1~3단계 구현 기록 (2026-12-10)

- `src/wav2txt/runtime.py` (`device.py` 대체): `detect_runtime()` → `RuntimeInfo`.
  - GPU가 여러 개면 nvidia-smi의 남은 메모리로 고른다. 번호를 맞추려고 `CUDA_DEVICE_ORDER=PCI_BUS_ID`를 기본값으로 둔다.
    사용자가 `CUDA_VISIBLE_DEVICES`나 다른 순서를 지정했으면 첫 GPU를 그대로 쓴다.
  - 정밀도: compute capability 8.0 이상이면 bf16, 아니면 fp32. MPS는 bf16(지금과 같음).
  - 지정한 장치(`--device cuda` 등)를 쓸 수 없으면 이유를 담은 오류를 낸다.
- §2.2의 "필요 메모리 기준으로 구간 길이 미리 줄이기"는 CUDA 측정값이 없어 **넣지 않았다**. 대신 다음을 넣었다.
  - 받아쓰기 중 메모리 부족(`torch.OutOfMemoryError`, MPS의 "out of memory")이 나면 그 구간을 반으로 줄여 다시 받아쓴다. 60초 아래로는 줄이지 않는다.
  - 모델을 올리다 메모리가 모자라면 장치 정보를 담은 분명한 오류를 낸다.
  - 5단계에서 필요 메모리를 재면 미리 줄이는 기준을 넣을지 다시 정한다.
- GPU 캐시 반환은 `release_cache()` 하나로 MPS와 CUDA를 모두 처리한다.
- `wav2txt --doctor`: 플랫폼, 장치, 변환 도구, 모델 버전, 오프라인 설정을 점검한다. 문제가 있으면 종료 코드 1.
- 웹 UI: 상단 장치 표시가 요약 문자열이 되었다(예: `Apple GPU (MPS, bf16)`). `/api/info`에 `runtime`(세부값)과 `converter_name`을 넣었다.
- 오디오 변환: `afconvert → ffmpeg → WAV만`. ffmpeg에는 `-protocol_whitelist file`을 줘서 재생 목록 속 URL 등을 따라가지 않게 했다.
  `fetch_test_audio.py`도 afconvert가 없으면 ffmpeg를 쓴다.
- 번들:
  - 기본 이름이 `wav2txt-bundle-<os>-<cpu>[-cu<major>]-py<ver>`로 바뀌었다.
  - `PLATFORM.json`에 os, machine, python, torch, cuda, min_driver를 기록한다.
  - CUDA 메이저 버전별 최소 드라이버는 NVIDIA CUDA Compatibility 문서의 minor version compatibility 표를 따른다(12.x ≥ 525.60.13, 13.x ≥ 580).
  - `uv.lock`의 torch 2.15.0은 Linux에서 nvidia-cuda-runtime 13.2를 쓴다. 그래서 Linux 번들은 `cu13`이 되고, 드라이버 580 이상이 필요하다.
- `install_offline.sh`:
  - Python, OS·CPU, (CUDA 번들이면) NVIDIA 드라이버 유무와 버전 순서로 점검한 뒤 손상 확인으로 넘어간다.
  - GPU가 없으면 `WAV2TXT_ALLOW_CPU=1`이나 터미널 확인이 있어야 계속한다.
  - `--check`는 점검만 하고, 설치가 끝나면 `wav2txt --doctor`를 실행한다.
  - 해시 확인은 `shasum`이 없으면 `sha256sum`을 쓴다.
- 확인:
  - 단위 테스트 184개가 통과했다(새 테스트: runtime 8, 메모리 부족 3, ffmpeg 4, 번들·설치·doctor 8).
  - 실제 모델 통합 테스트가 통과했다.
  - ko-2spk CLI 결과는 지난 평가 결과(hyp-auto.txt)와 글자 하나까지 같다.
  - CUDA 경로는 torch·nvidia-smi를 흉내 내 확인했을 뿐이고, 실제 GPU에서는 아직 돌려 보지 않았다(5단계).

## 11. 4~5단계 세부 계획 (2026-12-11)

§6과 §8의 4~5단계를 지금 코드(33d2efa) 기준으로 구체화한 것이다.

### 11.1 빌드 전에 확인할 것

서버에서 아래 두 명령의 결과를 받는다. 번들 모양이 여기서 정해진다.

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cat /etc/os-release; ldd --version | head -1; uname -m; python3 --version
```

- **드라이버 580 이상이어야 한다.** `uv.lock`의 torch 2.15.0은 CUDA 13(`cu13`)이다.
  드라이버가 더 낮으면 torch를 cu12 빌드로 바꾸고 `uv.lock`을 다시 고정해야 한다.
- **CPU가 aarch64**이면 NVIDIA 라이브러리 구성이 달라지므로 범위를 다시 정한다.

### 11.2 4단계: Linux 번들 만들기와 라이선스 검토

하는 곳: 인터넷이 되는 Linux x86_64 컴퓨터. GPU는 필요 없다.

1. **빌드 환경:** 서버와 같은 배포판·버전을 쓴다(Docker 컨테이너도 된다).
   - 빌드 컴퓨터의 glibc가 서버보다 새로우면 서버에서 돌지 않는 wheel이 골라질 수 있다.
   - Python 3.12와 `uv`를 설치한다.
2. **소스와 모델 옮기기**
   - 원격 저장소가 없으므로 `main`은 `git bundle`로 옮긴다.
   - Mac의 `models/`를 그대로 복사해 `--models-from`으로 쓴다. 모델 파일은 플랫폼과 관계없다.
     Mac과 같은 모델 버전(@48365bd/@3533c8c)이 들어가 비교가 공정해지고, Linux에서 HF 토큰이 필요 없다.
3. **번들 만들기**

   ```bash
   uv sync --frozen --group bundle
   uv run --group bundle python scripts/prepare_bundle.py --models-from models
   ```

   라이선스 점검에서 멈추는 것이 예상된 결과다. 그 보고서가 법무 검토 자료가 된다.
4. **검토 대상** (`uv.lock` 기준)
   - NVIDIA 독점 라이선스:
     - `nvidia-cublas`, `nvidia-cuda-runtime`, `nvidia-cuda-nvrtc`, `nvidia-cuda-cupti`, `nvidia-cuda-cccl`
     - `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cufile`, `nvidia-cusolver`, `nvidia-cusparse`, `nvidia-cusparselt-cu13`
     - `nvidia-nccl-cu13`, `nvidia-nvjitlink`, `nvidia-nvshmem-cu13`, `nvidia-nvtx`
     - `cuda-toolkit`, `cuda-bindings`, `cuda-pathfinder`
   - `triton`
   - Linux wheel에 동봉된 런타임: scipy·numpy의 OpenBLAS, libgfortran 등. macOS 검토와 구성이 다르다.
5. **allowlist 구조:** 검토 기준 플랫폼을 항목마다 적게 바꾼다(§5). 코드 작업이라 Mac에서 미리 할 수 있다.
6. **검증용 pytest:** 번들은 `--no-dev`라 pytest가 없다.
   - pytest wheel(MIT)과 그 의존성을 번들과 분리된 검증용 폴더로 받아 간다.
   - 이 작업도 Mac에서 미리 준비할 수 있다.
7. **완료 조건**
   - 라이선스 점검을 통과하고, 사내 승인 기록(누가·언제·근거)을 남긴다.
   - 번들 크기를 잰다.
   - `PLATFORM.json`이 `cu13`, `min_driver 580.65.06`인지 확인한다.

### 11.3 5단계: GPU 서버 검증

서버로 옮길 것:

- 번들
- 소스 사본: 번들에는 `scripts/evaluate.py`와 `tests/`가 들어가지 않는다.
- `samples/testsets`(약 1.0GB): VoxConverse 세트가 들어 있으므로 내부 서버에만 둔다.
- 비교 기준인 Mac의 `REPORT.md`와 `results.json`

| # | 검증 | 방법 | 통과 기준 |
|---|---|---|---|
| 5-1 | 설치 | `install_offline.sh --check`로 점검한 뒤 설치한다. 끝에서 `--doctor`가 자동 실행된다 | 점검 통과. doctor가 `CUDA n (GPU이름, 메모리, bf16)`을 보이고 종료 코드 0 |
| 5-2 | 테스트 | 단위 테스트와 `pytest -m integration` | 전부 통과 (개수는 같은 커밋을 Mac에서 돌린 결과와 견준다) |
| 5-3 | 정확도 | `scripts/evaluate.py`로 9개 세트를 auto와 known 두 방식으로 돌리고, Mac `REPORT.md`와 세트별로 비교 | 화자 수 추정이 Mac과 같아야 한다. 오차 범위(제안): DER과 단어 화자 정확도 ±1%p, CER ±0.5%p |
| 5-4 | 속도 | RTF, 모델 불러오기 시간, 첫 실행 준비 시간을 잰다. 긴 녹음은 62분 세트 기준 | 기록용. Mac RTF는 0.02~0.04 |
| 5-5 | 메모리 | 평가하는 동안 `nvidia-smi --query-gpu=memory.used --format=csv -l 1`로 최대값을 기록 | 10분 구간의 최대 사용량을 얻는다. 이 값으로 구간 길이를 미리 줄일지 정한다(§10) |
| 5-6 | GPU 선택 | GPU가 여러 개일 때만: 한 GPU를 바쁘게 만든 뒤 `--doctor` | 남은 메모리가 가장 많은 GPU를 고른다 |
| 5-7 | 오프라인 | 네트워크를 막고(`unshare -rn` 또는 `docker --network none`) 설치와 변환을 한다. `strace -f -e trace=connect`로 기록 | 외부 연결 시도 0건. `[offline] 차단된…` 로그 없음 |
| 5-8 | 웹 UI | `ssh -L 7860:127.0.0.1:7860 서버`로 접속해 파일 하나를 변환 | 화면에 CUDA 장치가 표시되고 결과가 정상이다 |

- 정확도 차이가 크면 먼저 원인을 조사한다.
  - MPS와 CUDA는 bf16 계산 결과가 조금씩 달라 작은 차이는 정상이다.
  - 장치별로 설정을 나누는 것은 마지막 수단이다.
- 결과는 `claudedocs/`에 검증 보고서로 남기고, §10 구현 기록을 갱신한다.

### 11.4 막혀 있는 것

1. 서버 사양 (§11.1의 명령 결과)
2. 인터넷 되는 Linux 빌드 환경이 있는지
3. NVIDIA 라이브러리 재배포의 사내 승인 (§5)
4. 실행 주체: 이 Mac에서 서버로 SSH 접속이 되면 Claude가 직접 실행한다. 안 되면 명령어 절차서(runbook)를 만들어 사람이 실행한다.
