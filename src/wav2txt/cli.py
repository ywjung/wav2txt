"""wav2txt 명령: WAV → 화자 분리된 TXT, 고르면 요약까지. 여러 녹음이면 보고서도 만든다 (오프라인 전용)."""

from __future__ import annotations

import wav2txt  # noqa: F401  가장 먼저 import해 오프라인 환경변수를 적용한다

import argparse
import json
import os
import platform
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from wav2txt.awake import stay_awake
from wav2txt.files import write_whole
from wav2txt.offline import ModelsNotFoundError, block_network, find_models, resolve_model_dir
from wav2txt.summary import SUMMARY_SUFFIX, Summarizer, SummaryError, add_summary_options, summary_path

if TYPE_CHECKING:
    from wav2txt.checks import Check
    from wav2txt.report import Recording

REPORT_NAME = "변환 보고서.html"
FIRST_NOTICE = 30.0  # 요약 모델이 이만큼(초) 답하지 않으면 기다리는 중이라고 알린다. 그 뒤로는 기다린 시간이 두 배가 될 때마다
COMMIT_FILE = Path(__file__).with_name("_commit")  # 번들을 만들 때만 넣는다 (scripts/prepare_bundle.py)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wav2txt",
        description="WAV 파일을 화자 분리된 TXT 대본으로 변환합니다. 인터넷 연결 없이 동작합니다.",
    )
    p.add_argument(
        "inputs", type=Path, nargs="*", metavar="input",
        help="입력 오디오 파일이나 폴더, 여러 개 가능 (WAV. afconvert·ffmpeg가 있으면 m4a·mp3 등도). "
        "폴더는 바로 안의 오디오 파일을 모두 변환한다. --summary와 함께 대본 TXT를 넣으면 변환 없이 요약만 한다",
    )
    p.add_argument("--doctor", action="store_true", help="이 컴퓨터의 실행 환경(장치·변환 도구·모델·오프라인 설정)을 점검하고 끝낸다")
    p.add_argument(
        "-o", "--output",
        help="출력 경로. 파일 하나면 TXT 경로, 여러 개이거나 '/'로 끝나면 TXT를 모을 폴더 (기본: 입력 파일 옆에 파일명.txt)",
    )
    p.add_argument("--model-dir", help="오프라인 번들의 models 폴더 (기본: $WAV2TXT_MODEL_DIR 또는 ./models)")
    p.add_argument("--language", default="ko", help="받아쓰기 언어 코드 (기본: ko, 자동 감지: auto)")
    p.add_argument("--num-speakers", type=int, help="화자 수 (알고 있을 때, 여러 파일이면 모든 파일에 적용)")
    p.add_argument("--min-speakers", type=int, help="최소 화자 수")
    p.add_argument("--max-speakers", type=int, help="최대 화자 수")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="연산 장치")
    p.add_argument(
        "--speaker-names",
        help="화자 이름을 처음 말한 순서대로, 쉼표로 나눠 지정 (예: '상담원,고객'). 비운 자리와 남는 화자는 화자N. "
        "지정하지 않으면 고객센터 통화로 보일 때 상담원·고객으로 적음",
    )
    p.add_argument(
        "--terms",
        help="업무 용어 교정 사전 파일 (기본: $WAV2TXT_TERMS 또는 모델 폴더 옆 terms.txt, 쓰지 않으려면 none). "
        "한 줄에 '바른 표기 = 틀린 표기1, 틀린 표기2'",
    )
    p.add_argument(
        "--transcript-mode",
        default="verbatim",
        choices=["verbatim", "clean"],
        help="verbatim: 말한 그대로, clean: '음', '어' 같은 군말 제거",
    )
    p.add_argument(
        "--summary", action="store_true", help="이 컴퓨터의 Ollama 모델로 대본을 요약해 TXT 옆에 '이름.요약.txt'로 저장한다",
    )
    add_summary_options(p)
    p.add_argument(
        "--resume", action="store_true",
        help="도중에 멈춘 변환을 이어서 한다. 이미 끝난 녹음은 건너뛰고, 대본만 있으면 요약만 만든다",
    )
    p.add_argument(
        "--report", action=argparse.BooleanOptionalAction,
        help=f"확인할 곳·할 일·걸린 시간을 모은 '{REPORT_NAME}'을 TXT와 같은 폴더에 만든다 (기본: 폴더나 여러 파일을 변환할 때만)",
    )
    return p



# 폴더에서 고르는 확장자. WAV 외 형식은 변환 도구(afconvert·ffmpeg)가 있을 때만 고른다
WAV_SUFFIXES = {".wav", ".wave"}
OTHER_AUDIO_SUFFIXES = {".m4a", ".mp3", ".aac", ".flac", ".aif", ".aiff", ".caf", ".mp4", ".ogg", ".opus", ".webm"}


class InputError(ValueError):
    pass


def _disk_name(path: Path) -> str:
    """디스크에서 한 파일이 되는 경로끼리 같은 값. 맥과 윈도우 디스크는 대소문자를, 맥은 한글을 풀어 쓴 이름(NFD)도 구분하지 않는다."""
    name = str(path.resolve())
    return unicodedata.normalize("NFC", name).lower() if sys.platform in ("darwin", "win32") else name


def _file_key(path: Path) -> tuple[str, int, int]:
    """같은 파일이면 같은 값. 이름만 보면 대소문자를 구분하는 디스크에서 다른 파일을 하나로 본다."""
    info = path.stat()
    return _disk_name(path), info.st_dev, info.st_ino


def plan_jobs(
    inputs: list[Path], output: Path | None, can_convert: bool, into_folder: bool = False
) -> list[tuple[Path, Path]]:
    """(입력 파일, 출력 TXT) 목록. 폴더는 바로 안의 오디오 파일로 펼친다. 문제가 있으면 변환을 시작하기 전에 InputError.

    into_folder면 파일이 하나여도 output을 (아직 없는) 폴더로 본다.
    """
    suffixes = WAV_SUFFIXES | (OTHER_AUDIO_SUFFIXES if can_convert else set())
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            try:
                inside = list(item.iterdir())
            except OSError as err:
                raise InputError(f"폴더를 읽을 수 없습니다: {item} ({err.strerror})") from None
            found = sorted(f for f in inside if f.is_file() and f.suffix.lower() in suffixes and not f.name.startswith("."))
            if not found:
                raise InputError(f"폴더에 변환할 오디오 파일이 없습니다: {item}")
            files.extend(found)
        elif item.is_file():
            files.append(item)
        else:
            raise InputError(f"입력 파일이 없습니다: {item}")
    files = list({_file_key(f): f for f in files}.values())  # 같은 파일을 두 번 넣었으면 한 번만

    single_file = len(inputs) == 1 and len(files) == 1 and not inputs[0].is_dir()
    if output is not None and single_file and not into_folder and not output.is_dir():
        jobs = [(files[0], output)]
    elif output is not None:
        if output.exists() and not output.is_dir():
            raise InputError(f"-o로 지정한 폴더가 이미 파일로 있습니다: {output}" if single_file else f"여러 파일을 변환할 때 -o는 폴더여야 합니다: {output}")
        jobs = [(f, output / f"{f.stem}.txt") for f in files]
    else:
        jobs = [(f, f.with_suffix(".txt")) for f in files]
    check_overlap(jobs)
    return jobs


def plan_summaries(texts: list[Path], output: Path | None, into_folder: bool = False) -> list[tuple[Path, Path]]:
    """(대본 TXT, 요약 TXT) 목록. 앞서 만든 요약('이름.요약.txt')은 뺀다('*.txt'로 다시 돌릴 때)."""
    for text in texts:
        if not text.is_file():
            raise InputError(f"입력 파일이 없습니다: {text}")
    texts = [t for t in texts if not unicodedata.normalize("NFC", t.name).endswith(SUMMARY_SUFFIX)]
    texts = list({_file_key(t): t for t in texts}.values())
    if not texts:
        raise InputError("요약할 대본이 없습니다 (이미 만든 요약은 다시 요약하지 않습니다)")
    if output is not None and len(texts) == 1 and not into_folder and not output.is_dir():
        jobs = [(texts[0], output)]
    elif output is not None and output.exists() and not output.is_dir():
        raise InputError(f"여러 파일을 요약할 때 -o는 폴더여야 합니다: {output}")
    else:
        jobs = [(t, (output or t.parent) / summary_path(t).name) for t in texts]
    check_overlap(jobs)
    return jobs


def check_overlap(jobs: list[tuple[Path, Path]]) -> None:
    """출력이 입력을 덮어쓰거나 두 출력이 한 파일이면 InputError."""
    seen: dict[str, Path] = {}
    for src, dst in jobs:
        key = _disk_name(dst)
        if key == _disk_name(src):
            raise InputError(f"출력이 입력 파일을 덮어씁니다: {src}")
        if key in seen:
            raise InputError(f"출력 파일 이름이 겹칩니다: {seen[key]}, {src} → {dst}")
        seen[key] = src


def log(message: str) -> None:
    print(f"[wav2txt] {message}", file=sys.stderr, flush=True)


class ProgressLog:
    """진행 상황을 로그로 남긴다. 단계가 바뀔 때는 바로, 같은 단계의 % 갱신은 interval초에 한 번만 찍는다."""

    def __init__(self, interval: float = 5.0, clock=time.monotonic, write=log) -> None:
        self.interval, self.clock, self.write = interval, clock, write
        self.last_base: str | None = None
        self.last_time = float("-inf")

    def __call__(self, stage: str) -> None:
        base = stage.rstrip("0123456789%() /").strip()
        now = self.clock()
        if base != self.last_base or now - self.last_time >= self.interval:
            self.write(f"{stage}...")
            self.last_base, self.last_time = base, now


def timing_summary(timings: dict[str, float], total: float) -> str:
    parts = [
        ("모델 불러오기", timings.get("load_asr", 0.0) + timings.get("load_diarization", 0.0)),
        ("받아쓰기(TXT 변환)", timings.get("transcribe")),
        ("화자 분리", timings.get("diarize")),
        ("한 번 더 듣기", timings.get("again")),
    ]
    return " · ".join([*(f"{name} {value:.1f}초" for name, value in parts if value), f"합계 {total:.1f}초"])


def check_writable(jobs: list[tuple[Path, Path]]) -> None:
    """TXT를 쓸 수 없는 곳이면 변환을 시작하기 전에 InputError (긴 변환이 끝난 뒤에 실패하지 않게)."""
    for folder in dict.fromkeys(dst.parent for _, dst in jobs):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            raise InputError(f"출력 폴더를 만들 수 없습니다: {folder} ({err.strerror})") from err
        if not os.access(folder, os.W_OK | os.X_OK):
            raise InputError(f"출력 폴더에 쓸 수 없습니다: {folder}")
    for _, dst in jobs:
        if dst.exists() and not (dst.is_file() and os.access(dst, os.W_OK)):
            raise InputError(f"출력 파일을 쓸 수 없습니다: {dst}")


@contextmanager
def tell_waiting(prefix: str) -> Iterator[Callable[[], None]]:
    """요약 모델이 오래 답하지 않으면 알린다. 답이 오기 시작하면 내준 것을 부른다."""
    answered = threading.Event()

    def watch() -> None:
        waited, following = 0.0, FIRST_NOTICE
        while not answered.wait(following - waited):
            waited, following = following, following * 2
            spent = f"{waited:.0f}초" if waited < 60 else f"{waited / 60:.0f}분"
            log(
                f"{prefix}Ollama가 아직 답하지 않습니다 · {spent}째 기다리는 중 "
                "(모델을 불러오거나 긴 대본을 읽는 중이거나, 다른 프로그램이 Ollama를 쓰고 있을 수 있습니다)"
            )

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield answered.set
    finally:
        answered.set()
        watcher.join()


def write_summary(
    summarizer: Summarizer, transcript: str, dst: Path, prefix: str = "", timings: dict[str, float] | None = None
) -> str:
    started = time.perf_counter()
    log(f"{prefix}요약({summarizer.model}) 만드는 중 · 대본 {len(transcript):,}자...")
    with tell_waiting(prefix) as answered:
        summary = summarizer.summarize(transcript, on_text=lambda _: answered(), timings=timings)
    write_whole(dst, summary + "\n")
    log(f"{prefix}요약 저장: {dst} · {time.perf_counter() - started:.1f}초")
    return summary


@stay_awake()
def summarize_transcripts(jobs: list[tuple[Path, Path]], summarizer: Summarizer) -> int:
    """이미 있는 대본 TXT를 요약한다. 한 파일이 실패해도 나머지는 계속한다."""
    failed = 0
    for i, (src, dst) in enumerate(jobs, 1):
        prefix = f"[{i}/{len(jobs)}] {src.name} · " if len(jobs) > 1 else ""
        try:
            write_summary(summarizer, src.read_text(encoding="utf-8-sig"), dst, prefix)
        except (SummaryError, OSError, UnicodeDecodeError) as err:
            failed += 1
            log(f"{prefix}실패: {src} - {'UTF-8로 저장한 TXT만 읽을 수 있습니다' if isinstance(err, UnicodeDecodeError) else err}")
    if len(jobs) > 1:
        log(f"완료: 요약 {len(jobs) - failed}개 · 실패 {failed}개")
    return 1 if failed else 0


def log_checks(prefix: str, checks: Sequence[Check], reported: bool) -> None:
    from wav2txt.checks import count_places

    if checks:
        kinds = " · ".join(f"{check.title} {len(check.places)}" if check.places else check.title for check in checks)
        hidden = not reported and any(check.places for check in checks)
        log(f"{prefix}확인할 곳 {count_places(checks)}곳: {kinds}" + (" (자리는 --report로 만드는 보고서에 나옵니다)" if hidden else ""))


def finished_recordings(jobs: list[tuple[Path, Path]], report: Path | None) -> dict[int, Recording]:
    """이미 변환한 녹음들. {jobs에서의 번호: 보고서에 적을 것}. 실패했거나 화자를 가리지 못한 녹음은 다시 변환하게 뺀다."""
    from wav2txt.pipeline import UNKNOWN_SPEAKER
    from wav2txt.render import speaker_names
    from wav2txt.report import Recording, Report

    before = Report.saved(report) if report else None
    kept = {_disk_name(r.source): r for r in before.recordings} if before else {}
    finished = {}
    for i, (src, dst) in enumerate(jobs, 1):
        record = kept.get(_disk_name(src))
        if not dst.is_file() or (record and (record.error or _disk_name(record.transcript) != _disk_name(dst))):
            continue
        if record is None and before and before.unfinished:  # 모두 다시 변환하다 멈췄다. 있는 대본은 그 전에 만든 것이다
            continue
        if UNKNOWN_SPEAKER not in speaker_names(dst.read_text(encoding="utf-8-sig", errors="replace")):
            finished[i] = record or Recording.from_transcript(src, dst)
    return finished


def doctor(args: argparse.Namespace, out=print) -> int:
    """설치 직후나 새 서버에서 실행 환경을 점검한다. 문제가 없으면 0, 있으면 1."""
    import torch

    from wav2txt.audio import find_converter
    from wav2txt.offline import OFFLINE_ENV
    from wav2txt.runtime import detect_runtime

    ok = True
    # 버전 번호는 번들마다 같을 수 있어, 어느 코드가 설치되었는지는 커밋으로 확인한다
    commit = COMMIT_FILE.read_text(encoding="utf-8").strip() if COMMIT_FILE.is_file() else ""
    out(f"버전: wav2txt {wav2txt.__version__} ({f'커밋 {commit}' if commit else '커밋 기록 없음'})")
    cuda = f" (CUDA {torch.version.cuda})" if torch.version.cuda else ""
    out(f"플랫폼: {sys.platform} {platform.machine()} · Python {platform.python_version()} · torch {torch.__version__}{cuda}")

    try:
        rt = detect_runtime(args.device)
    except RuntimeError as err:
        out(f"장치: 오류 - {err}")
        ok = False
    else:
        out(f"장치: {rt.summary()}")
        if rt.device.startswith("cuda"):
            free = f" · 남은 메모리 {rt.gpu_free_gb:.1f}GB" if rt.gpu_free_gb is not None else ""
            driver = f" · 드라이버 {rt.driver_version}" if rt.driver_version else ""
            out(f"  GPU {rt.gpu_count}개 · compute capability {rt.compute_capability}{free}{driver}")
        elif rt.device == "cpu":
            out("  주의: GPU를 찾지 못해 CPU로 동작합니다. 긴 녹음은 매우 오래 걸립니다.")

    converter = find_converter()
    if converter:
        out(f"오디오 변환: {converter.name} ({converter.path}) → WAV 외 형식(m4a·mp3 등)도 받습니다")
    else:
        out("오디오 변환: 없음 → WAV만 받습니다 (Linux에서는 ffmpeg를 설치하면 m4a·mp3 등도 받습니다)")

    model_dir = resolve_model_dir(args.model_dir)
    try:
        find_models(model_dir)
    except ModelsNotFoundError as err:
        out(f"모델: 찾지 못함 - {err}")
        ok = False
    else:
        revisions_file = model_dir / "REVISIONS.json"
        revisions = json.loads(revisions_file.read_text(encoding="utf-8")) if revisions_file.is_file() else {}
        names = ", ".join(f"{r['repo_id']}@{r['revision'][:7]}" for r in revisions.values()) or "버전 기록 없음"
        out(f"모델: {model_dir} ({names})")

    from wav2txt.terms import TERMS_FILE, TermsError, load_terms

    try:
        terms = load_terms(args.terms, model_dir)
    except TermsError as err:
        out(f"용어 사전: 오류 - {err}")
        ok = False
    else:
        out(f"용어 사전: {terms.source} (틀린 표기 {len(terms)}개)" if terms
            else f"용어 사전: 없음 (--terms, $WAV2TXT_TERMS 또는 {model_dir.parent / TERMS_FILE})")

    try:
        summarizer = Summarizer(args.ollama_url, args.summary_model)
    except SummaryError as err:
        out(f"요약: 오류 - {err}")
        ok = False
    else:
        try:
            out(f"요약: {summarizer.check()} 모델을 쓸 수 있습니다 (Ollama {summarizer.host}:{summarizer.port})")
        except SummaryError as err:  # 요약은 골라 쓰는 기능이라 없어도 변환은 된다
            out(f"요약: 지금은 쓸 수 없습니다. 변환에는 지장이 없습니다 - {err}")

    missing = [k for k, v in OFFLINE_ENV.items() if os.environ.get(k) != v]
    out("오프라인 설정: 적용됨" if not missing else f"오프라인 설정: 빠짐 ({', '.join(missing)})")
    ok = ok and not missing

    out("결과: 사용할 수 있습니다" if ok else "결과: 위 문제를 해결해야 합니다")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    block_network()  # 라이브러리가 몰래 접속을 시도하면 기다리지 않고 즉시 실패시킨다

    if args.doctor:
        return doctor(args)
    if not args.inputs:
        parser.error("입력 파일이나 폴더를 지정하세요 (환경 점검만 하려면 --doctor)")

    from wav2txt.audio import find_converter  # 표준 라이브러리만 쓴다

    want_summary = args.summary or args.summary_model is not None
    texts = [p for p in args.inputs if p.suffix.lower() == ".txt" and not p.is_dir()]
    try:
        # Path로 바꾸면 끝의 '/'가 사라져 'out/'이 파일 이름이 된다
        into_folder = bool(args.output) and args.output.endswith(("/", os.sep))
        output = Path(args.output) if args.output else None
        if texts and not want_summary:
            raise InputError(f"TXT는 녹음이 아닙니다. 대본을 요약하려면 --summary를 붙이세요: {texts[0]}")
        if texts and len(texts) < len(args.inputs):
            raise InputError("대본 TXT 요약과 녹음 변환은 따로 실행하세요")
        if texts and args.report:
            raise InputError("보고서는 녹음을 변환할 때만 만들 수 있습니다 (--report를 빼고 다시 실행하세요)")
        if texts:
            jobs = plan_summaries(texts, output, into_folder)
        else:
            jobs = plan_jobs(args.inputs, output, find_converter() is not None, into_folder)
        summaries = [(src, summary_path(dst)) for src, dst in jobs] if want_summary and not texts else []
        several = len(jobs) > 1 or any(p.is_dir() for p in args.inputs)
        want_report = not texts and (several if args.report is None else args.report)
        # 대본이 여러 폴더에 흩어지면 첫 대본 옆에 둔다
        reports = [(jobs[0][0], jobs[0][1].with_name(REPORT_NAME))] if want_report else []
        check_overlap(jobs + summaries + reports)
        check_writable(jobs + summaries + reports)
    except InputError as err:
        log(str(err))
        return 2

    total = len(jobs)
    made: dict[int, Recording] = {}  # 보고서에 적을 녹음들. {jobs에서의 번호: 녹음}

    def complete(recording: Recording) -> bool:
        """더 할 일이 없는가. 말이 없는 녹음은 요약을 만들지 않으므로 대본만 있으면 된다."""
        return not recording.error and not (want_summary and recording.lines and not recording.summary)

    left = list(enumerate(jobs, 1))
    if args.resume and texts:
        left = [(i, job) for i, job in left if not job[1].exists()]
    elif args.resume:
        made = finished_recordings(jobs, reports[0][1] if reports else None)
        left = [(i, job) for i, job in left if i not in made or not complete(made[i])]
    if len(left) < total:
        log(f"이미 끝난 {'요약' if texts else '녹음'} {total - len(left)}개는 건너뜁니다")
    if not left:
        log("모두 끝나 있어 할 일이 없습니다 (처음부터 다시 하려면 --resume을 빼세요)")
        return 0

    summarizer = None
    if want_summary:  # 긴 변환이 끝난 뒤에야 요약할 수 없다고 알게 되지 않도록 먼저 확인한다
        try:
            summarizer = Summarizer(args.ollama_url, args.summary_model)
            summarizer.check()
        except SummaryError as err:
            log(str(err))
            return 2
    if texts:
        return summarize_transcripts([job for _, job in left], summarizer)

    from wav2txt.pipeline import Options  # torch 등 무거운 라이브러리는 불러오지 않는다

    try:  # 모델·오디오를 불러오기 전에 옵션부터 확인한다
        options = Options(
            language=None if args.language == "auto" else args.language,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            transcript_mode=args.transcript_mode,
        )
    except ValueError as err:
        log(str(err))
        return 2

    from wav2txt.terms import TermsError, load_terms

    model_dir = resolve_model_dir(args.model_dir)
    try:
        terms = load_terms(args.terms, model_dir)
    except TermsError as err:
        log(str(err))
        return 2
    names = [n.strip() for n in (args.speaker_names or "").split(",")]
    if not any(names):
        names = []
    if args.speaker_names is not None and not names:
        log("--speaker-names에 이름이 없습니다 (예: --speaker-names 상담원,고객)")
        return 2

    try:
        paths = find_models(model_dir)
    except ModelsNotFoundError as err:
        log(str(err))
        return 2

    # 무거운 라이브러리는 인자 확인이 끝난 뒤에 불러온다
    from wav2txt.audio import load_audio
    from wav2txt.pipeline import Wav2TxtPipeline
    from wav2txt.render import name_speakers, render_txt, replace_names
    from wav2txt.report import Recording, Report
    from wav2txt.second_hearing import hear_again

    started = time.perf_counter()
    earlier = sum(r.took + r.summary_took for r in made.values())  # 전에 끝난 녹음에 걸린 시간
    pipeline = Wav2TxtPipeline(paths, device=args.device, terms=terms)
    try:
        runtime = pipeline.runtime
    except RuntimeError as err:
        log(str(err))
        return 2
    log(
        f"장치 {runtime.summary()}"
        + (f" · 용어 사전 {len(terms)}개 ({terms.source})" if terms else "")
        + (f" · 파일 {total}개" if total > 1 else "")
    )

    notes = [(f"장치 {runtime.summary()}", "변환과 요약을 모두 이 컴퓨터 안에서 했습니다.")]
    if summarizer is not None:
        notes.append((f"요약 {summarizer.model}", "요약은 모델이 쓴 글이라 숫자와 약속은 대본에서 확인하세요."))
    if terms:
        notes.append((f"용어 사전 {len(terms)}개", "받아쓴 뒤 틀린 표기를 바로잡는 데 썼습니다."))
    notes.append(("정확도 미측정", "받아쓰기가 얼마나 정확한지는 재지 않았습니다. 확인할 곳이 틀린 곳을 모두 짚지는 못합니다."))
    unreported = ""

    def save_report() -> None:
        """녹음이 하나 끝날 때마다 부른다. 도중에 멈춰도 끝난 녹음까지는 보고서에 남는다."""
        nonlocal unreported
        for _, path in reports:
            try:
                Report(
                    path, [made[i] for i in sorted(made)], earlier + time.perf_counter() - started, notes,
                    planned=total, summarize=want_summary,
                ).write()
            except OSError as err:  # 대본은 이미 저장했다
                if not unreported:
                    log(f"보고서를 저장하지 못했습니다: {path} - {err}")
                unreported = str(err)
            else:
                unreported = ""

    def listen(clips) -> list:
        heard = pipeline.transcribe_clips(clips, options)
        return [terms.apply_words(words) for words in heard] if terms else heard

    failed: list[tuple[Path, str]] = []
    partial: list[Path] = []  # 화자 분리만 실패해 화자 구분 없이 저장한 파일
    unsummarized: list[tuple[Path, str]] = []  # 대본은 저장했지만 요약하지 못한 파일

    def convert(i: int, src: Path, dst: Path) -> None:
        prefix = f"[{i}/{total}] " if total > 1 else ""
        file_started = time.perf_counter()
        progress = ProgressLog(write=lambda m: log(prefix + m))
        try:
            audio = load_audio(src)
            log(f"{prefix}{src.name} · 오디오 {len(audio) / 16000:.1f}초")
            result = pipeline.run(audio, options, progress=progress)
            if result.warnings and dst.exists():  # 전에 화자까지 붙여 둔 대본을 온전하지 않은 대본으로 덮어쓰지 않는다
                dst = dst.with_name(f"{dst.stem} (화자 구분 없음){dst.suffix}")
            roles = {} if names else result.roles  # 이름을 정해 주었으면 그대로 따른다
            lines = name_speakers(result.utterances, names) if names else replace_names(result.utterances, roles)
            write_whole(dst, render_txt(lines))
        except Exception as err:  # 한 파일이 실패해도 나머지는 계속 변환한다
            failed.append((src, str(err) or type(err).__name__))
            made[i] = Recording(src, error=failed[-1][1], took=time.perf_counter() - file_started)
            log(f"{prefix}실패: {src} - {failed[-1][1]}")
            return
        if reports:  # 다르게 들린 말은 보고서에만 나온다
            progress("자신 없는 곳을 한 번 더 듣는 중")
            again_started = time.perf_counter()
            try:
                result.second = hear_again(listen, audio, result)
            except Exception as err:  # noqa: BLE001  대본은 이미 저장했다
                log(f"{prefix}자신 없는 곳을 한 번 더 듣지 못했습니다. 대본에는 지장이 없습니다: {err}")
            result.timings["again"] = time.perf_counter() - again_started
        recording = made[i] = Recording.converted(
            src, dst, result, lines, args.num_speakers == 1, took=time.perf_counter() - file_started,
        )
        speakers = "화자 구분 없음" if result.warnings else f"화자 {len(result.speakers)}명"
        log(f"{prefix}단어 {len(result.words)}개 · {speakers} · 발화 {len(result.utterances)}줄")
        if roles:
            changes = ", ".join(f"{who} → {roles[who]}" for who in result.speakers if who in roles)
            log(f"{prefix}고객센터 통화로 보여 이름을 바꿔 적습니다: {changes} (그대로 두려면 --speaker-names 화자1,화자2)")
        if result.warnings:
            partial.append(src)
        for warning in result.warnings:
            log(f"{prefix}주의: {warning}")
        if not result.words:
            log(f"{prefix}주의: 말소리를 찾지 못해 빈 TXT를 저장합니다 (녹음이 비었거나 잘못된 파일인지 확인하세요)")
        log(f"{prefix}시간: " + timing_summary(result.timings, recording.took))
        log(f"{prefix}저장: {dst}")
        if want_summary and not recording.lines:
            log(f"{prefix}요약할 말이 없어 요약은 만들지 않습니다")
        log_checks(prefix, recording.checks, bool(reports))

    def summarize(i: int, src: Path) -> None:
        prefix = f"[{i}/{total}] {src.name} · " if total > 1 else ""
        recording, timings = made[i], {}
        known, saved = recording.checks, summary_path(recording.transcript)
        summary_started = time.perf_counter()
        try:
            transcript = recording.transcript.read_text(encoding="utf-8-sig", errors="replace")
            recording.add_summary(write_summary(summarizer, transcript, saved, prefix, timings), saved, transcript)
            log_checks(prefix, [check for check in recording.checks if check not in known], bool(reports))
        except (SummaryError, OSError) as err:
            recording.summary_error = str(err)
            unsummarized.append((src, str(err)))
            log(f"{prefix}요약 실패: {err}")
        recording.summary_took = time.perf_counter() - summary_started
        recording.summary_load = timings.get("load_summary", 0.0)

    stopped = False
    try:
        with stay_awake():
            for i, (src, dst) in left:
                if i not in made:  # 있으면 대본은 있고 요약만 없다
                    convert(i, src, dst)
                    save_report()
            # 요약은 대본을 모두 저장한 뒤에 만든다. 다른 프로그램이 Ollama를 쓰고 있으면 오래 기다리는데, 그동안 변환까지 멈추지 않게
            waiting = [(i, src) for i, (src, _) in left if not made[i].error and not complete(made[i])]
            if waiting and total > 1:
                log(f"변환을 마쳤습니다. 이제 요약 {len(waiting)}개를 만듭니다")
            for i, src in waiting:
                summarize(i, src)
                save_report()
    except KeyboardInterrupt:
        stopped = True
        save_report()

    if reports and not unreported:
        log(f"보고서 저장: {reports[0][1]} (대화 내용이 들어 있습니다)")
    if stopped:
        texted, summed = sum(not r.error for r in made.values()), sum(bool(r.summary) for r in made.values())
        done = f"대본 {texted}개 · 요약 {summed}개를" if want_summary else f"{texted}개를"
        log(f"멈췄습니다. {total}개 가운데 {done} 마쳤습니다" + (" (같은 명령에 --resume을 붙이면 이어서 합니다)" if total > 1 else ""))
        return 130
    if total > 1:
        log(
            f"완료: 성공 {len(left) - len(failed) - len(partial)}개"
            + (f" · 화자 구분 없이 저장 {len(partial)}개" if partial else "")
            + (f" · 요약 실패 {len(unsummarized)}개" if unsummarized else "")
            + f" · 실패 {len(failed)}개 · 합계 {time.perf_counter() - started:.1f}초"
        )
        for src in partial:
            log(f"  화자 구분 없음: {src}")
        for src, message in unsummarized:
            log(f"  요약 실패: {src} - {message}")
        for src, message in failed:
            log(f"  실패: {src} - {message}")
    return 1 if failed or partial or unsummarized or unreported else 0


if __name__ == "__main__":
    sys.exit(main())
