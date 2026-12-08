# NOTICE — 모델 출처 표시

wav2txt 오프라인 번들에는 아래 두 모델의 가중치가 원본 그대로(수정 없이) 들어 있습니다.
정확한 커밋은 `models/REVISIONS.json`, 원본 모델 카드 사본은 `licenses/MODEL_CARD_*.md`에 있습니다.

## Cohere Transcribe 2.0

- 원본: https://huggingface.co/CohereLabs/cohere-transcribe-2.0
- 저작자: Cohere Labs
- 라이선스: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- 변경 사항: 없음 (평가용 이미지, 테스트 음성, FP8 GPU 전용 스케일 파일은 번들에서 제외)

## pyannote speaker-diarization-community-1

- 원본: https://huggingface.co/pyannote/speaker-diarization-community-1
- 저작자: pyannote (모델 카드에 표기된 저작자). 하위 모델의 출처는 모델 카드의 인용 항목을 따릅니다:
  segmentation (Plaquet & Bredin, 2023), embedding (WeSpeaker, Wang et al., 2023), clustering (VBx, Landini et al., 2022)
- 라이선스: Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/
- 변경 사항: 없음
- 이 모델은 Hugging Face에서 사용 조건(연락처 공유)에 동의한 계정으로 내려받았습니다.

## 소프트웨어

파이썬 패키지별 라이선스와 검토 내역은 `licenses/THIRD_PARTY_NOTICES.md`에 있습니다.
