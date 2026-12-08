"""wav2txt 명령: WAV → 화자 분리된 TXT (오프라인 전용)."""

from __future__ import annotations

import wav2txt  # noqa: F401  가장 먼저 import해 오프라인 환경변수를 적용한다

import argparse
import sys
import time
from pathlib import Path

from wav2txt.offline import ModelsNotFoundError, block_network, find_models, resolve_model_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wav2txt",
        description="WAV 파일을 화자 분리된 TXT 대본으로 변환합니다. 인터넷 연결 없이 동작합니다.",
    )
    p.add_argument("input", type=Path, help="입력 WAV 파일")
    p.add_argument("-o", "--output", type=Path, help="출력 TXT 경로 (기본: 입력 파일명.txt)")
    p.add_argument("--model-dir", help="오프라인 번들의 models 폴더 (기본: $WAV2TXT_MODEL_DIR 또는 ./models)")
    p.add_argument("--language", default="ko", help="받아쓰기 언어 코드 (기본: ko, 자동 감지: auto)")
    p.add_argument("--num-speakers", type=int, help="화자 수 (알고 있을 때)")
    p.add_argument("--min-speakers", type=int, help="최소 화자 수")
    p.add_argument("--max-speakers", type=int, help="최대 화자 수")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="연산 장치")
    p.add_argument(
        "--transcript-mode",
        default="verbatim",
        choices=["verbatim", "clean"],
        help="verbatim: 말한 그대로, clean: '음', '어' 같은 군말 제거",
    )
    return p


def log(message: str) -> None:
    print(f"[wav2txt] {message}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    block_network()  # 라이브러리가 몰래 접속을 시도하면 기다리지 않고 즉시 실패시킨다

    if not args.input.is_file():
        log(f"입력 파일이 없습니다: {args.input}")
        return 2
    output = args.output or args.input.with_suffix(".txt")

    try:
        paths = find_models(resolve_model_dir(args.model_dir))
    except ModelsNotFoundError as err:
        log(str(err))
        return 2

    # 무거운 라이브러리는 인자 확인이 끝난 뒤에 불러온다
    from wav2txt.audio import load_audio
    from wav2txt.pipeline import Options, Wav2TxtPipeline

    started = time.perf_counter()
    audio = load_audio(args.input)
    pipeline = Wav2TxtPipeline(paths, device=args.device)
    log(f"오디오 {len(audio) / 16000:.1f}초 · 장치 {pipeline.device}")

    options = Options(
        language=None if args.language == "auto" else args.language,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        transcript_mode=args.transcript_mode,
    )
    result = pipeline.run(audio, options, progress=lambda stage: log(f"{stage}..."))
    output.write_text(result.txt, encoding="utf-8")

    log(
        f"단어 {len(result.words)}개 · 화자 {len(result.speakers)}명 · 발화 {len(result.utterances)}줄 · "
        f"{time.perf_counter() - started:.1f}초"
    )
    log(f"저장: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
