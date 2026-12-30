"""wav2txt-ui: 브라우저에서 오디오를 올려 화자 분리 결과를 확인하는 로컬 테스트 서버.

- 파이썬 표준 라이브러리 HTTP 서버만 쓴다 (추가 패키지·외부 CDN 없음 → 오프라인·라이선스 조건 충족)
- 기본으로 이 컴퓨터(127.0.0.1)에서만 접속된다
- 모델은 서버 시작 때 한 번 불러와 계속 유지한다
- 시험 녹음 폴더(scripts/fetch_test_audio.py가 만든 samples/testsets)가 있으면 화면에서 골라 쓸 수 있다
"""

from __future__ import annotations

import wav2txt  # noqa: F401  가장 먼저 import해 오프라인 환경변수를 적용한다

import argparse
import errno
import io
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
import webbrowser
import zipfile
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urlparse, urlsplit

import numpy as np

from wav2txt.audio import SAMPLE_RATE
from wav2txt.awake import stay_awake
from wav2txt.edits import Part, edit_line, read_parts
from wav2txt.kept import KEEP_DAYS, ResultStore, resolve_results_dir, result_from_record, result_to_record
from wav2txt.models import Utterance
from wav2txt.number_check import unheard_numbers
from wav2txt.offline import ModelsNotFoundError, block_network, find_models, resolve_model_dir
from wav2txt.pipeline import UNKNOWN_SPEAKER, WITHOUT_SPEAKERS, JobCancelled
from wav2txt.references import DEFAULT_DIR, ReferenceExists, save_reference
from wav2txt.render import render_txt, replace_names
from wav2txt.summary import SUMMARY_SUFFIX, Summarizer, SummaryCancelled, SummaryError, add_summary_options

MAX_UPLOAD_BYTES = 4 * 1024**3  # 4 GiB: WAV 파일 형식의 최대 크기 (44.1kHz 스테레오 16비트로 약 6시간)
UPLOAD_READ_BYTES = 8 * 1024**2  # 올린 파일을 이만큼씩 받아 임시 파일에 쓴다(메모리에 통째로 두지 않음)
MAX_JOBS_KEPT = 20  # 끝난 작업 기록을 메모리에 이만큼 들고 있는다 (기다리거나 도는 작업은 지우지 않는다)
MAX_JOBS_LISTED = 100  # 최근 결과를 한 번에 물어볼 수 있는 개수. 메모리에서 밀려난 것은 디스크에서 읽는다(--results)
MAX_PENDING_JOBS = 3  # 차례를 기다리거나 도는 파일 변환 작업의 최대 개수 (3시간 파일이면 변환 하나에 약 5분)
MAX_LIVE_CHUNK_BYTES = 16 * 1024**2  # 마이크 소리 한 번에 보내는 양 (16kHz float32로 약 4분)
MAX_TERMS_BYTES = 16 * 1024**2  # 용어 사전 저장 요청의 최대 크기 (항목 2만 개가 약 2MB다. 1MB였을 때는 1만 개쯤에서 저장이 막혔다)
MAX_SUMMARY_BYTES = 4 * 1024**2  # 요약할 대본의 최대 크기 (3시간 녹음의 대본이 약 0.3MB)
MAX_PENDING_SUMMARIES = 2  # 한꺼번에 만드는 요약 (창을 여러 개 열고 계속 눌러도 모델에 끝없이 쌓이지 않게)
MAX_SUMMARIES_KEPT = 10  # 끝난 요약을 이만큼 들고 있는다
MAX_LIVE_SESSIONS = 2  # 동시에 열어 둘 마이크 녹음 (새로 열면 소리가 가장 오래 오지 않은 것을 버린다)
# 끝난 마이크 녹음 소리를 들고 있을 개수 (하나가 4시간이면 int16으로 약 460MB). 받다가 연결이 끊기면 다시 받을 수 있게 둔다.
# 동시에 녹음할 수 있는 만큼 둬야, 비슷한 때 끝난 두 녹음 가운데 먼저 끝난 쪽이 받기 전에 사라지지 않는다
MAX_LIVE_AUDIO_KEPT = MAX_LIVE_SESSIONS
# 변환한 파일의 소리도 들고 있는다(16kHz 16비트, 1시간에 약 115MB). 새로 고친 화면은 고른 파일을 잃으므로 이것으로 다시 듣는다.
# 합이 이보다 커지면 오래된 것부터 버린다. 마지막 것은 혼자서 넘어도 둔다
MAX_FILE_AUDIO_BYTES = 512 * 1024**2
MAX_CHANGE_BYTES = 64 * 1024  # 화자 이름이나 고친 줄 저장 요청의 최대 크기
MAX_NAME_CHARS = 30  # 화면의 이름 칸과 같다
NO_EDITS: Mapping[int, Sequence[Part]] = MappingProxyType({})
TESTSETS_ENV = "WAV2TXT_TESTSETS_DIR"
# 이 컴퓨터에서만 열었을 때 받아들일 Host 이름. 다른 이름이면 DNS 리바인딩(외부 웹페이지가 이 서버를 자기 주소처럼 부름)으로 본다
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
TESTSET_FIELDS = ("name", "description", "language", "kind", "duration", "num_speakers", "license", "attribution")


class PipelineLike(Protocol):
    def load(self, progress: Any = ...) -> dict[str, float]: ...
    def run(self, audio: Any, options: Any, progress: Any = ...) -> Any: ...
    def transcribe_chunk(self, audio: Any, options: Any) -> Any: ...
    def attribute(self, audio: Any, words: Any, options: Any, progress: Any = ..., timings: Any = ...) -> Any: ...


@dataclass
class Job:
    id: str
    filename: str
    options: dict[str, Any]
    status: str = "queued"  # queued → running → done | error | cancelled
    kind: str = "file"  # file: 올린 파일 변환, live: 마이크 녹음 마무리
    live_id: str | None = None  # 마이크 녹음이면 그 녹음의 id
    lines: list[dict[str, Any]] | None = None  # 마이크 녹음에서 받아쓴 줄 전체 (화자를 붙이지 못하면 화면이 이것을 보여 준다)
    stage: str = "대기 중"
    created: float = field(default_factory=time.time)
    finished: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    use_terms: bool = True  # 용어 사전을 적용했는가 (변환할 때 고르고, 끝난 뒤에도 바꿀 수 있다)
    names: dict[str, str] = field(default_factory=dict)  # 사용자가 정한 화자 이름 (화면을 새로 고쳐도 남게)
    edits: dict[int, tuple[Part, ...]] = field(default_factory=dict)  # 사용자가 고친 줄 (raw의 줄 번호 → 조각들)
    summary: dict[str, Any] | None = None  # 마지막으로 다 만든 요약 {model, text, unheard, source}
    keep_error: str | None = None  # 디스크에 남기지 못한 까닭
    raw: Any = field(default=None, repr=False)  # 용어 교정 전 결과. 사전을 고치면 다시 변환하지 않고 이것으로 새로 적용한다
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def pending(self) -> bool:
        return self.status in ("queued", "running")

    def to_json(self) -> dict[str, Any]:
        end = self.finished or time.time()
        return {
            "id": self.id,
            "filename": self.filename,
            "kind": self.kind,
            "options": self.options,
            "terms": self.use_terms,
            "names": self.names,
            "status": self.status,
            "stage": self.stage,
            "elapsed": round(end - self.created, 1),
            "result": self.result if not self.pending else None,  # 화자를 다시 나누는 동안에는 전 결과가 남아 있다
            "error": self.error,
            "lines": self.lines if self.status in ("cancelled", "error") else None,
            "summary": self.summary,
            "keep_error": self.keep_error,
        }

    def to_item(self) -> dict[str, Any]:
        """최근 결과 목록의 한 줄. 대본은 넣지 않는다(3시간 녹음이면 몇 MB다)."""
        result = self.result or {}
        return {
            "id": self.id, "filename": self.filename, "status": self.status, "created": self.created,
            "duration": result.get("duration"), "speakers": len(result.get("speakers", ())), "fixed": bool(self.names or self.edits),
            "summary": self.summary is not None,
        }


@dataclass
class SummaryJob:
    id: str
    model: str
    source: str  # 요약한 대본. 새로 고친 화면이 그 뒤로 대본이 바뀌었는지 견준다
    of: str | None = None  # 이 대본의 작업 번호. 다 만들면 그 작업에 적어 둔다
    status: str = "running"  # running → done | error | cancelled
    text: str = ""  # 지금까지 쓴 글
    unheard: list[tuple[int, int]] = field(default_factory=list)  # 다 쓴 글에서 대본에 없는 숫자의 자리 (자바스크립트가 세는 UTF-16)
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_json(self) -> dict[str, Any]:
        elapsed = round((self.finished or time.time()) - self.created, 1)
        return {
            "id": self.id, "model": self.model, "status": self.status, "text": self.text, "unheard": self.unheard,
            "error": self.error, "elapsed": elapsed, "source": self.source if self.status == "done" else None,
        }


def _to_int16(audio: np.ndarray) -> np.ndarray:
    """[-1, 1] 소리 → int16. 3시간 녹음을 한꺼번에 바꾸면 사본만 1GB가 넘어 나눠서 한다."""
    out = np.empty(len(audio), dtype=np.int16)
    for i in range(0, len(audio), 2**22):
        out[i : i + 2**22] = np.clip(audio[i : i + 2**22], -1.0, 1.0) * 32767
    return out


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


class EditsWouldBeLost(ValueError):
    """화자를 다시 나누면 줄이 바뀌어 고친 줄을 옮길 수 없다. 사용자가 버려도 된다고 해야 한다."""


class TooBusy(ValueError):
    """이미 하고 있는 일이 많아 더 받을 수 없다."""


def _int_or_none(value: str | None) -> int | None:
    if value in (None, "", "auto"):
        return None
    try:
        number = int(value)
    except ValueError:
        number = 0
    if not 1 <= number <= 50:
        raise ValueError("화자 수는 1~50 사이의 정수여야 합니다")
    return number


def parse_options(query: dict[str, list[str]]):
    from wav2txt.pipeline import Options

    def get(name: str) -> str | None:
        return query.get(name, [None])[0]

    language = get("language") or "ko"
    mode = get("transcript_mode") or "verbatim"
    if mode not in ("verbatim", "clean"):
        raise ValueError("transcript_mode는 verbatim 또는 clean이어야 합니다")
    return Options(
        language=None if language == "auto" else language,
        num_speakers=_int_or_none(get("num_speakers")),
        min_speakers=_int_or_none(get("min_speakers")),
        max_speakers=_int_or_none(get("max_speakers")),
        transcript_mode=mode,
    )


def wants_terms(query: dict[str, list[str]], default: bool = True) -> bool:
    """용어 사전을 적용할지: terms=on | off. 적지 않으면 default."""
    value = query.get("terms", [None])[0]
    if value not in (None, "on", "off"):
        raise ValueError("terms는 on 또는 off여야 합니다")
    return default if value is None else value == "on"


def named_txt(result: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """화면에 보이는 이름으로 만든 TXT. 화면(index.html의 currentTxt)이 만드는 것과 같아야 요약이 지금 대본의 것인지 견줄 수 있다."""
    shown = {s: names.get(s) or result["roles"].get(s) or s for s in result["speakers"]}
    if all(speaker == name for speaker, name in shown.items()):
        return result["txt"]
    lines = [Utterance(u["speaker"], u["start"], u["end"], u["text"], (), tuple(u["overlap"])) for u in result["utterances"] if u["text"]]
    return render_txt(replace_names(lines, shown))


def _file_stem(filename: str) -> str:
    """녹음 파일 이름에서 확장자를 뺀, 어느 컴퓨터에서나 풀 수 있는 이름."""
    stem = Path(unicodedata.normalize("NFC", filename).replace("\\", "/")).stem  # 맥이 풀어 적은 한글은 윈도에서 자모로 보인다
    return re.sub(r'[/:*?"<>|\x00-\x1f]', "_", stem)[:70].strip(" .") or "대본"


def carry_names(names: Mapping[str, str], before: Any, after: Any) -> dict[str, str]:
    """화자를 다시 나누면 번호가 바뀔 수 있다. 정한 이름을 같은 말을 가장 많이 나눠 가진 새 화자에게 하나씩 옮긴다."""
    owners = {(w.start, w.end): u.speaker for u in before.utterances for w in u.words}
    shared = Counter((owners.get((w.start, w.end)), u.speaker) for u in after.utterances for w in u.words)
    carried: dict[str, str] = {}
    given: set[str] = set()
    for (old, new), _ in shared.most_common():
        if old in given or new in carried:
            continue
        given.add(old)
        carried[new] = names.get(old, "")
    return {speaker: name for speaker, name in carried.items() if name}


# 타임라인 막대: 같은 화자의 단어 사이가 이 값(초) 이하로 비면 한 막대로 잇는다
SPAN_GAP = 0.5


def speech_spans(utterances: Any, max_gap: float = SPAN_GAP) -> list[dict[str, Any]]:
    """대본 단어의 시간과 최종 화자로 타임라인 막대를 만든다.

    화자 분리 원본 구간은 대본과 화자가 다를 수 있고(경계 보정) 0.1초짜리 조각이 많아, 막대가 대본·소리와
    어긋나 보인다. 막대는 대본에 적힌 말이 실제로 나온 시간만 그린다.
    """
    spans: list[dict[str, Any]] = []
    for u in utterances:
        words = u.words or ()
        times = [(w.start, w.end) for w in words] or [(u.start, u.end)]
        for start, end in times:
            last = spans[-1] if spans else None
            if last and last["speaker"] == u.speaker and start - last["end"] <= max_gap:
                last["end"] = max(last["end"], end)
            else:
                spans.append({"speaker": u.speaker, "start": start, "end": end})
    return [{**x, "start": round(float(x["start"]), 3), "end": round(float(x["end"]), 3)} for x in spans]


def result_to_json(result: Any, edits: Mapping[int, Sequence[Part]] = NO_EDITS) -> dict[str, Any]:
    """화면이 그릴 결과. edits는 사용자가 고친 줄이다. 지운 줄은 되돌릴 수 있게 빈 줄로 남기고 TXT에서만 뺀다."""
    def r(x: float) -> float:
        return round(float(x), 3)

    rows = [
        (line, part, u)
        for line, original in enumerate(result.utterances)
        for part, u in enumerate(edit_line(original, edits[line]) if line in edits else [original])
    ]
    shown = replace(result, utterances=[u for line, _, u in rows if u.text or line not in edits]) if edits else result
    # 화자의 순서(화면의 색)는 줄을 고쳐도 바뀌지 않는다. 줄을 모두 다른 사람에게 준 화자는 뺀다
    speakers = [s for s in result.speakers if s in shown.speakers] + [s for s in shown.speakers if s not in result.speakers]
    silent = {t.speaker for t in result.turns} - set(result.speakers) - set(speakers)
    processing = sum(v for k, v in result.timings.items() if not k.startswith("load"))
    return {
        "duration": r(result.duration),
        "speakers": speakers + sorted(silent),
        "roles": result.roles,  # 고치기 전 대본으로 가린다: 줄을 고치는 동안 상담원·고객 이름이 사라지지 않게
        "utterances": [
            {
                "line": line,
                "part": part,
                "speaker": u.speaker,
                "start": r(u.start),
                "end": r(u.end),
                "text": u.text,
                "words": [
                    {"text": w.text, "start": r(w.start), "end": r(w.end), "confidence": None if w.confidence is None else round(w.confidence, 2)}
                    for w in u.words
                ],
                "overlap": list(u.overlap),
            }
            for line, part, u in rows
        ],
        "edits": {str(line): [asdict(p) for p in parts] for line, parts in sorted(edits.items())},
        "turns": [{"speaker": t.speaker, "start": r(t.start), "end": r(t.end)} for t in result.turns],
        "spans": speech_spans(shown.utterances),
        "word_count": len(result.words),
        "timings": {k: round(v, 2) for k, v in result.timings.items()},
        "rtf": round(processing / result.duration, 3) if result.duration else None,
        "txt": shown.txt,
        "warnings": list(result.warnings),
    }


def list_testsets(testsets_dir: Path | None) -> list[dict[str, Any]]:
    """시험 녹음 폴더에서 audio.wav와 meta.json이 모두 있는 세트를 이름순으로 돌려준다."""
    if testsets_dir is None or not testsets_dir.is_dir():
        return []
    sets = []
    for meta_file in sorted(testsets_dir.glob("*/meta.json")):
        if not (meta_file.parent / "audio.wav").is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sets.append({k: meta.get(k) for k in TESTSET_FIELDS} | {"name": meta_file.parent.name})
    return sets


def resolve_testsets_dir(cli_value: str | None) -> Path | None:
    """--testsets > $WAV2TXT_TESTSETS_DIR > ./samples/testsets(있을 때만)."""
    value = cli_value or os.environ.get(TESTSETS_ENV)
    if value:
        return Path(value).expanduser().resolve()
    default = Path.cwd() / "samples" / "testsets"
    return default if default.is_dir() else None


class App:
    """작업 목록과 파이프라인을 들고 있는 서버 상태."""

    def __init__(
        self, pipeline: PipelineLike, info: dict[str, Any], testsets_dir: Path | None = None, terms: Any = None,
        summarizer: Summarizer | None = None, references_dir: Path | None = None, results: ResultStore | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.info = info
        self.testsets_dir = testsets_dir
        self.terms = terms  # TermsStore. 없으면(--terms none) 용어를 고치지 않고 화면에서도 관리하지 않는다
        self.summarizer = summarizer  # 없으면 화면에 요약 칸이 나오지 않는다
        self.references_dir = references_dir  # 고친 대본을 정답 원고로 저장할 폴더. 없으면 저장하지 않는다(녹음이 디스크에 남으므로)
        self.results = results  # 끝난 결과를 남길 폴더. 없으면(--results none) 메모리에만 두어 서버를 끄면 사라진다
        self.summaries: OrderedDict[str, SummaryJob] = OrderedDict()
        self.model_status = "loading"
        self.model_error: str | None = None
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self._jobs_lock = threading.RLock()
        self.live: OrderedDict[str, tuple[Any, Any, bool]] = OrderedDict()  # id → (LiveSession, Options, 용어 사전 적용)
        self._result_lock = threading.Lock()  # 끝난 결과는 하나씩 고치고 쓴다: 용어를 다시 적용하는 동안 고친 줄이 옛 결과로 덮이지 않게
        self.live_audio_kept: OrderedDict[str, np.ndarray] = OrderedDict()  # 작업 id → 녹음 소리(int16)
        self.file_audio_kept: OrderedDict[str, np.ndarray] = OrderedDict()  # 작업 id → 변환한 파일의 소리(int16)
        self.uploads: set[Path] = set()  # 올린 파일을 담은 임시 폴더들 (읽고 나면 바로 지운다)
        # 파일 변환은 하나씩: 차례가 온 작업만 소리를 읽는다(기다리는 동안은 임시 파일로만 둠)
        self._file_turn = threading.Lock()

    def preload(self) -> None:
        try:
            self.pipeline.load()
            self.model_status = "ready"
        except Exception as err:  # noqa: BLE001  화면에 보여 주기 위해 모든 오류를 받는다
            self.model_status = "error"
            self.model_error = f"{type(err).__name__}: {err}"

    # ---------- 올린 파일 ----------
    def new_upload_folder(self) -> Path:
        folder = Path(tempfile.mkdtemp(prefix="wav2txt-upload-"))
        self.uploads.add(folder)
        return folder

    def drop_upload_folder(self, folder: Path) -> None:
        shutil.rmtree(folder, ignore_errors=True)
        self.uploads.discard(folder)

    def close(self) -> None:
        """서버를 끝낼 때: 변환을 기다리던 녹음이 임시 폴더에 남지 않게 지운다 (작업 스레드는 정리할 틈 없이 멈춘다)."""
        for folder in list(self.uploads):
            self.drop_upload_folder(folder)

    # ---------- 남겨 둔 결과 ----------
    def job(self, job_id: str) -> Job | None:
        """이 번호의 작업. 메모리에 없으면 디스크에 남긴 것을 읽는다. 오래 찾지 않은 것부터 메모리에서 밀려난다."""
        with self._jobs_lock:
            job = self.jobs.get(job_id) or self._read_kept(job_id)
            if job is not None:
                self.jobs[job_id] = job
                self.jobs.move_to_end(job_id)
                self._drop_extra_jobs()
            return job

    def _drop_extra_jobs(self) -> None:
        # 오래된 기록부터 지우되, 기다리거나 도는 작업은 남긴다(화면이 그 작업을 계속 확인하고 있다)
        done = [i for i, j in self.jobs.items() if not j.pending]
        for old in done[: max(0, len(self.jobs) - MAX_JOBS_KEPT)]:
            del self.jobs[old]
            self.file_audio_kept.pop(old, None)

    def _read_kept(self, job_id: str) -> Job | None:
        kept = self.results.load(job_id) if self.results is not None else None
        if kept is None:
            return None
        try:
            raw = result_from_record(kept.pop("raw")) if kept["raw"] is not None else None
            edits = {int(line): tuple(Part(**p) for p in parts) for line, parts in kept.pop("edits").items()}
            kept.pop("raw", None)
            job = Job(id=job_id, raw=raw, edits=edits, **kept)
            if raw is not None:
                job.result = self._corrected(raw, job.use_terms, edits)
            return job
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):  # 사람이 고쳤거나 망가진 파일
            return None

    def _peek(self, job_id: str) -> Job | None:
        """job()과 같지만 메모리에 올리지 않는다. 지난 결과를 여럿 훑을 때 보고 있는 결과와 그 소리가 밀려나지 않게."""
        with self._jobs_lock:
            return self.jobs.get(job_id) or self._read_kept(job_id)

    def transcripts_zip(self, ids: Sequence[str]) -> bytes | None:
        """이 작업들의 대본과 요약을 담은 ZIP. 받을 대본이 하나도 없으면 None."""
        packed, used = io.BytesIO(), set()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
            for job_id in ids:
                with self._result_lock:
                    job = self._peek(job_id)
                    if job is None or job.pending or job.result is None:
                        continue
                    files = {".txt": named_txt(job.result, job.names)}
                    if job.summary is not None:
                        files[SUMMARY_SUFFIX] = job.summary["text"] + "\n"
                stem = first = _file_stem(job.filename)
                n = 1
                while stem.casefold() in used:  # 이름이 같은 녹음. 맥과 윈도는 대소문자도 가리지 않는다
                    n += 1
                    stem = f"{first} ({n})"
                used.add(stem.casefold())
                for suffix, text in files.items():
                    entry = zipfile.ZipInfo(stem + suffix, time.localtime(job.created)[:6])
                    entry.external_attr, entry.compress_type = 0o644 << 16, zipfile.ZIP_DEFLATED
                    z.writestr(entry, text.encode("utf-8"))
        return packed.getvalue() if used else None

    def _keep(self, job: Job, status: str | None = None) -> None:
        """작업을 디스크에 남긴다(소리는 빼고). _result_lock을 잡고 부른다. 남기지 못해도 대본은 화면에서 볼 수 있다."""
        if self.results is None or (job.pending and status is None):
            return
        final = replace(job, status=status or job.status)
        record = {
            name: getattr(final, name)
            for name in ("filename", "options", "status", "kind", "live_id", "lines", "stage", "created", "finished", "error", "use_terms", "names", "summary")
        }
        record["edits"] = {line: [asdict(p) for p in parts] for line, parts in job.edits.items()}
        try:
            record["raw"] = result_to_record(job.raw) if job.raw is not None else None
            self.results.save(job.id, final.to_item(), record)
            job.keep_error = None
        except Exception as err:  # noqa: BLE001  까닭을 화면에 보여 준다
            reason = err.strerror if isinstance(err, OSError) and err.strerror else f"{type(err).__name__}: {err}"
            job.keep_error = f"결과를 이 컴퓨터에 저장하지 못했습니다. 서버를 끄면 사라지니 TXT로 받아 두세요 ({reason})"

    def delete_job(self, job_id: str) -> bool:
        """작업을 메모리와 디스크에서 지운다. 없는 작업이면 False."""
        with self._result_lock, self._jobs_lock:
            job = self.jobs.get(job_id)
            if job is not None and job.pending:
                raise ValueError("변환이 끝나거나 취소한 뒤에 지울 수 있습니다")
            on_disk = self.results is not None and self.results.delete(job_id)  # 지우지 못하면 OSError: 메모리에도 그대로 둔다
            for kept in (self.jobs, self.file_audio_kept, self.live_audio_kept):
                kept.pop(job_id, None)
            return on_disk or job is not None

    def drop_old_results(self, every: float = 3600) -> None:
        """남긴 지 오래된 결과를 지우기를 되풀이한다(서버를 몇 주씩 켜 두어도 기한을 지키게)."""
        while self.results is not None:
            try:
                self.results.drop_old()
            except OSError as err:
                print(f"[ui] 오래된 결과를 지우지 못했습니다: {err}", file=sys.stderr)
            time.sleep(every)

    # ---------- 용어 사전 ----------
    def terms_state(self, editable: bool) -> dict[str, Any]:
        """화면에 보일 사전 상태. 네트워크에 연 서버(editable=False)에서는 내용을 보내지 않는다(사람 이름 등이 있을 수 있다)."""
        if self.terms is None:
            return {"available": False, "editable": False, "count": 0}
        terms, version, error = self.terms.state()
        state = {"available": True, "editable": editable, "count": len(terms.entries) if terms else 0}  # 사전 창에 보이는 줄 수
        if editable:
            state |= {
                "path": str(self.terms.path),
                "version": version,
                "error": error,
                "entries": [
                    {"canonical": c, "variants": v, "section": terms.sections.get(c, "")} for c, v in (terms.entries if terms else [])
                ],
            }
        return state

    def save_terms(self, body: bytes) -> dict[str, Any]:
        """화면에서 고친 사전을 파일에 쓴다. 형식이 틀리면 ValueError(TermsError 포함)."""
        if self.terms is None:
            raise ValueError("용어 사전을 쓰지 않도록 실행했습니다 (--terms none)")
        try:
            data = json.loads(body)
            entries = [(e["canonical"], e["variants"]) for e in data["entries"]]
            valid = all(isinstance(c, str) and isinstance(v, list) and all(isinstance(x, str) for x in v) for c, v in entries)
            version = data["version"]
        except (ValueError, KeyError, TypeError):
            valid, version = False, None
        if not valid or not isinstance(version, str):
            raise ValueError("용어 사전 요청의 형식이 틀렸습니다")
        self.terms.save(entries, version)
        return self.terms_state(editable=True)

    def _corrected(self, result: Any, use_terms: bool, edits: Mapping[int, Sequence[Part]] = NO_EDITS) -> dict[str, Any]:
        """용어를 고치고 사용자가 고친 줄을 입힌 결과 JSON. use_terms가 False면 용어는 받아쓴 그대로."""
        terms = self.terms.current() if self.terms is not None and use_terms else None
        return result_to_json(replace(result, utterances=terms.apply(result.utterances)) if terms else result, edits)

    def _corrected_lines(self, lines: list[dict[str, Any]], use_terms: bool) -> list[dict[str, Any]]:
        """용어를 고친 실시간 받아쓰기 줄. use_terms가 False면 받아쓴 그대로."""
        terms = self.terms.current() if self.terms is not None and use_terms else None
        return [{**line, "text": terms.apply_text(line["text"])} for line in lines] if terms else list(lines)

    def reapply_terms(self, job_id: str, query: dict[str, list[str]]) -> Job | None:
        """끝난 작업의 대본에 지금 사전을 다시 적용하거나(terms=on) 받아쓴 그대로 되돌린다(off). 없는 작업이면 None."""
        with self._result_lock:
            job = self.job(job_id)
            if job is not None and job.raw is not None and job.result is not None:
                job.use_terms = wants_terms(query, default=job.use_terms)
                job.result = self._corrected(job.raw, job.use_terms, job.edits)
                self._keep(job)
            return job

    # ---------- 줄 고치기 ----------
    def edit_line(self, job_id: str, body: bytes) -> Job | None:
        """끝난 작업의 한 줄을 고치거나(parts) 원래대로 되돌린다(parts가 null). 없는 작업이면 None."""
        try:
            asked = json.loads(body)
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            raise ValueError("고친 줄의 형식이 틀렸습니다")
        with self._result_lock:
            job = self.job(job_id)
            if job is None:
                return None
            if job.pending or job.raw is None or job.result is None:
                raise ValueError("변환이 끝난 대본만 고칠 수 있습니다")
            line, original = asked.get("line"), job.raw.utterances
            if type(line) is not int or not 0 <= line < len(original):
                raise ValueError("없는 줄입니다")
            parts = read_parts(asked.get("parts"), {*job.raw.speakers, *(p.speaker for ps in job.edits.values() for p in ps)})
            edits = {k: v for k, v in job.edits.items() if k != line}
            if parts is not None and parts != (Part(original[line].speaker),):  # 받아쓴 것과 같아졌으면 고친 줄이 아니다
                edits[line] = parts
            job.result, job.edits = self._corrected(job.raw, job.use_terms, edits), edits
            self._keep(job)
            return job

    # ---------- 화자 이름 ----------
    def set_names(self, job_id: str, body: bytes) -> Job | None:
        """사용자가 정한 화자 이름을 작업에 적어 둔다. 없는 작업이면 None."""
        try:
            names = json.loads(body)
        except ValueError:
            names = None
        if not isinstance(names, dict) or not all(isinstance(n, str) and len(n) <= MAX_NAME_CHARS for n in names.values()):
            raise ValueError("화자 이름 요청의 형식이 틀렸습니다")
        with self._result_lock:
            job = self.job(job_id)
            if job is not None:
                job.names = names
                self._keep(job)
            return job

    # ---------- 화자만 다시 나누기 ----------
    def split_again(self, job_id: str, query: dict[str, list[str]]) -> Job | None:
        """받아쓴 단어는 그대로 두고 화자만 다시 나눈다. 실패하거나 멈추면 전 결과가 그대로 남는다. 없는 작업이면 None."""
        from wav2txt.pipeline import Options

        asked = parse_options(query)
        with self._result_lock:
            job = self.job(job_id)
            if job is None:
                return None
            if job.pending or job.raw is None:
                raise ValueError("변환이 끝난 대본만 화자를 다시 나눌 수 있습니다")
            sound = self._kept_sound(job_id)
            if sound is None:
                raise ValueError("녹음이 서버에 남아 있지 않아 화자만 다시 나눌 수 없습니다. 파일을 골라 다시 변환해 주세요")
            if job.edits and query.get("edits") != ["drop"]:
                raise EditsWouldBeLost(f"고친 줄 {len(job.edits)}개가 사라집니다")
            self.check_capacity()
            options = replace(
                Options(**job.options), num_speakers=asked.num_speakers, min_speakers=asked.min_speakers, max_speakers=asked.max_speakers
            )
            job.cancel.clear()
            job.error, job.stage, job.status = None, "대기 중", "queued"
        threading.Thread(target=self._split_again, args=(job, sound, options), daemon=True).start()
        return job

    @stay_awake()
    def _split_again(self, job: Job, sound: np.ndarray, options: Any) -> None:
        progress = self._progress(job)

        def work() -> None:
            self._wait_for_turn(progress)
            try:
                before = job.raw
                result = self.pipeline.attribute(
                    sound.astype(np.float32) / 32767, before.words, options, progress=progress,
                    timings={k: v for k, v in before.timings.items() if k != "diarize"},
                )
            finally:
                self._file_turn.release()
            if UNKNOWN_SPEAKER in result.speakers:
                raise RuntimeError(" ".join(result.warnings[0].replace(WITHOUT_SPEAKERS, "").split()))
            # 전에 화자 분리에 실패했다는 알림(늘 맨 앞에 있다)은 이제 맞지 않는다
            lost = before.warnings[1:] if UNKNOWN_SPEAKER in before.speakers else before.warnings
            result = replace(result, warnings=[*lost, *result.warnings])
            with self._result_lock:
                job.names, job.edits, job.options = carry_names(job.names, before, result), {}, options.__dict__
                job.raw, job.result = result, self._corrected(result, job.use_terms)

        self._finish(job, work, failed="done")

    # ---------- 정답 원고 ----------
    def save_reference(self, job_id: str, replace: bool) -> Path | None:
        """고친 대본과 녹음을 정답 원고로 저장하고 그 폴더를 돌려준다. 없는 작업이면 None."""
        assert self.references_dir is not None
        job = self.job(job_id)
        if job is None:
            return None
        if job.result is None:
            raise ValueError("변환이 끝난 대본만 저장할 수 있습니다")
        wav = self.recording_wav(job_id)
        if wav is None:
            raise ValueError("녹음이 서버에 남아 있지 않아 저장할 수 없습니다. 다시 변환해 주세요")
        return save_reference(self.references_dir, job.id, job.filename, job.options.get("language"), wav, job.result, job.names, replace)

    # ---------- 요약 ----------
    def summary_state(self) -> dict[str, Any]:
        """화면에 보일 요약 설정: 기본 모델과, 지금 이 컴퓨터의 Ollama에서 고를 수 있는 모델들."""
        if self.summarizer is None:
            return {"available": False, "model": None, "models": [], "error": None}
        models, error = [], None
        try:
            models = self.summarizer.models()
        except SummaryError as err:
            error = str(err)
        return {"available": True, "model": self.summarizer.model, "models": models, "error": error}

    def start_summary(self, transcript: str, model: str | None, of: str | None = None) -> SummaryJob:
        """대본을 요약하기 시작한다. 화면이 보고 있는 대본(바꾼 화자 이름과 고친 용어가 든 TXT)을 그대로 받는다.

        of는 그 대본의 작업 번호다. 다 만든 요약을 그 작업에 적어 둔다. 대본 없이 번호만 오면 그 작업의 대본을 쓴다.
        """
        if self.summarizer is None:
            raise ValueError("요약을 쓰지 않는 서버입니다")
        if of and not transcript:
            with self._result_lock:
                job = self._peek(of)
                if job is None or job.pending or job.result is None:
                    raise ValueError("이 대본은 서버에 남아 있지 않습니다")
                transcript = named_txt(job.result, job.names)
        if not transcript.strip():
            raise ValueError("요약할 말이 없습니다")
        with self._jobs_lock:
            running = sum(1 for s in self.summaries.values() if s.status == "running")
            if running >= MAX_PENDING_SUMMARIES:
                raise TooBusy(f"이미 요약을 {running}개 만들고 있습니다. 끝나거나 멈춘 뒤에 다시 하세요")
            job = SummaryJob(id=uuid.uuid4().hex[:12], model=model or self.summarizer.model, source=transcript, of=of)
            self.summaries[job.id] = job
            done = [i for i, s in self.summaries.items() if s.status != "running"]
            for old in done[: max(0, len(self.summaries) - MAX_SUMMARIES_KEPT)]:
                del self.summaries[old]
        threading.Thread(target=self._summarize, args=(job, transcript), daemon=True).start()
        return job

    @stay_awake()
    def _summarize(self, job: SummaryJob, transcript: str) -> None:
        def show(text: str) -> None:
            job.text = text

        status = "error"
        try:
            job.text = text = self.summarizer.summarize(transcript, job.model, on_text=show, cancel=job.cancel)
            job.unheard = [(_utf16_len(text[:start]), _utf16_len(text[:end])) for start, end in unheard_numbers(text, transcript)]
            with self._result_lock:
                made_from = self._peek(job.of) if job.of else None  # 그사이 지운 결과면 되살리지 않는다
                if made_from is not None:
                    made_from.summary = {"model": job.model, "text": text, "unheard": job.unheard, "source": transcript}
                    self._keep(made_from)
            status = "done"
        except SummaryCancelled:
            status = "cancelled"
        except SummaryError as err:
            job.error = str(err)
        except Exception as err:  # noqa: BLE001  까닭을 화면에 보여 준다
            job.error = f"{type(err).__name__}: {err}"
        finally:
            job.finished = time.time()
            job.status = status  # 화면이 끝난 것을 본 순간 글과 까닭도 있게 맨 나중에 적는다

    def cancel_summary(self, summary_id: str) -> SummaryJob | None:
        job = self.summaries.get(summary_id)
        if job is not None:
            job.cancel.set()
        return job

    def testset_audio(self, name: str) -> Path | None:
        """목록에 있는 세트 이름일 때만 audio.wav 경로를 돌려준다(경로 조작 방지)."""
        if name not in {t["name"] for t in list_testsets(self.testsets_dir)}:
            return None
        return self.testsets_dir / name / "audio.wav"

    def check_capacity(self) -> None:
        """기다리는 파일 변환이 너무 많으면 ValueError (파일을 받기 전에 확인한다)."""
        with self._jobs_lock:
            pending = sum(1 for j in self.jobs.values() if j.pending and j.kind == "file")
        if pending >= MAX_PENDING_JOBS:
            raise ValueError(f"변환을 기다리는 작업이 {pending}개라 더 받을 수 없습니다. 하나를 취소하거나 끝난 뒤에 다시 올려 주세요")

    def submit(self, upload: Path, filename: str, query: dict[str, list[str]]) -> Job:
        """upload(임시 폴더 안의 파일)를 변환한다. 그 임시 폴더는 작업이 끝나면 지운다(거절할 때는 부른 쪽이 지운다)."""
        options, use_terms = parse_options(query), wants_terms(query)  # 잘못된 값은 여기서 ValueError
        self.check_capacity()
        job = self._new_job(filename, options, use_terms=use_terms)
        threading.Thread(target=self._run, args=(job, upload, options), daemon=True).start()
        return job

    def _new_job(
        self, filename: str, options: Any, kind: str = "file", live_id: str | None = None, use_terms: bool = True
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12], filename=filename, options=options.__dict__, kind=kind, live_id=live_id, use_terms=use_terms
        )
        with self._jobs_lock:
            self.jobs[job.id] = job
            self._drop_extra_jobs()
        return job

    def recent_jobs(self, ids: list[str]) -> list[dict[str, Any]]:
        """이 번호들 가운데 아직 남아 있는 작업. 네트워크에 연 서버에서 남의 작업이 보이지 않게, 번호를 모르면 알려 주지 않는다."""
        found = []
        for job_id in ids:
            job = self.jobs.get(job_id)
            item = job.to_item() if job is not None else self.results.item(job_id) if self.results is not None else None
            if item is not None:
                found.append(item)
        return found

    def cancel_job(self, job_id: str) -> Job | None:
        """작업을 취소한다. 기다리던 작업은 바로, 도는 작업은 다음 진행 알림 지점(받아쓰기 10분 구간·화자 분리 묶음)에서 멈춘다."""
        job = self.job(job_id)
        if job is not None and job.pending:
            job.cancel.set()
            job.stage = "취소하는 중"
        return job

    @staticmethod
    def _progress(job: Job) -> Any:
        def progress(stage: str) -> None:
            if job.cancel.is_set():
                raise JobCancelled
            job.stage = stage

        return progress

    def _wait_for_turn(self, progress: Any) -> None:
        """다른 파일 변환이 끝날 때까지 기다려 차례(_file_turn)를 잡는다. 기다리는 동안에도 취소를 받는다."""
        progress("다른 작업이 끝나기를 기다리는 중")
        while not self._file_turn.acquire(timeout=0.2):
            progress("다른 작업이 끝나기를 기다리는 중")

    def _finish(self, job: Job, work: Any, failed: str | None = None) -> None:
        """work()를 돌려 작업 상태를 정하고, 보여 줄 대본이 있으면 디스크에 남긴다.

        failed는 실패하거나 멈춰도 둘 상태다(화자를 다시 나누다 멈추면 전 결과가 그대로 '완료'다).
        """
        job.status = "running"
        status, stage = "error", "오류"
        try:
            work()
            status, stage = "done", "완료"
        except JobCancelled:
            status, stage = "cancelled", "취소됨"
        except Exception as err:  # noqa: BLE001
            job.error = f"{type(err).__name__}: {err}"
        finally:
            if failed and status != "done":
                status, stage = failed, "완료"
            with self._result_lock:
                job.finished, job.stage = job.finished or time.time(), stage
                if job.raw is not None or job.lines:
                    self._keep(job, status)
                job.status = status  # 화면이 끝난 것을 본 순간 까닭도 있고 디스크에도 남아 있게 맨 나중에 적는다

    # ---------- 마이크 실시간 받아쓰기 ----------
    def start_live(self, query: dict[str, list[str]]) -> str:
        from wav2txt.live import LiveSession

        if self.model_status != "ready":
            raise ValueError("모델이 아직 준비되지 않았습니다")
        options, use_terms = parse_options(query), wants_terms(query)
        session = LiveSession(lambda audio: self.pipeline.transcribe_chunk(audio, options))
        with self._jobs_lock:
            self.live[session.id] = (session, options, use_terms)
            while len(self.live) > MAX_LIVE_SESSIONS:
                self.live.popitem(last=False)
        return session.id

    def live_audio(
        self, session_id: str, data: bytes, rate: int, start: int | None = None, shown: int | None = None
    ) -> dict[str, Any] | None:
        """마이크 소리(float32 little-endian, mono)를 받아 새로 받아쓴 줄을 돌려준다. 없는 녹음이면 None.

        start(이 소리가 몇 번째 샘플부터인지)와 shown(화면에 이미 있는 줄 수)을 주면, 답이 전달되지 않아 같은 소리를
        다시 보내도 소리가 겹치거나 줄이 빠지지 않는다.
        """
        with self._jobs_lock:
            entry = self.live.get(session_id)
            if entry is None:
                return None
            self.live.move_to_end(session_id)  # 녹음 중인 것이 창을 닫아 버려진 녹음보다 먼저 버려지지 않게
        if len(data) % 4:
            raise ValueError("소리 데이터 길이가 4바이트(float32)의 배수가 아닙니다")
        samples = np.frombuffer(data, dtype="<f4").astype(np.float32)
        if not np.all(np.isfinite(samples)):
            raise ValueError("소리 데이터에 숫자가 아닌 값이 있습니다")
        if not 8000 <= rate <= 192000:
            raise ValueError("rate는 8000~192000 사이여야 합니다")
        if min(start or 0, shown or 0) < 0:
            raise ValueError("from과 lines는 0 이상이어야 합니다")
        session, _, use_terms = entry
        failed = len(session.errors)
        lines = session.feed(samples, rate, start)
        if shown is not None:
            lines = session.lines[shown:]
        return {"lines": self._corrected_lines(lines, use_terms), "duration": round(session.duration, 2), "errors": session.errors[failed:]}

    def finish_live(self, session_id: str) -> Job | None:
        """녹음을 마치고, 남은 받아쓰기와 화자 분리를 작업(Job)으로 돌린다. 없는 녹음이면 None.

        이미 마친 녹음이면 그 작업을 돌려준다(답이 전달되지 않아 화면이 다시 물은 경우).
        """
        with self._jobs_lock:
            entry = self.live.pop(session_id, None)
            if entry is None:
                return next((j for j in self.jobs.values() if j.live_id == session_id), None)
            session, options, use_terms = entry
            job = self._new_job("마이크 녹음", options, kind="live", live_id=session_id, use_terms=use_terms)
        threading.Thread(target=self._finish_live, args=(job, session, options), daemon=True).start()
        return job

    def _kept_sound(self, job_id: str) -> np.ndarray | None:
        with self._jobs_lock:
            audio = self.live_audio_kept.get(job_id)
            return audio if audio is not None else self.file_audio_kept.get(job_id)

    def recording_wav(self, job_id: str) -> bytes | None:
        """끝난 작업의 소리를 WAV(16kHz mono 16bit)로. 밀려나 버렸으면 None."""
        audio = self._kept_sound(job_id)
        if audio is None:
            return None
        from scipy.io import wavfile

        buffer = io.BytesIO()
        wavfile.write(buffer, SAMPLE_RATE, audio)
        return buffer.getvalue()

    @stay_awake()
    def _finish_live(self, job: Job, session: Any, options: Any) -> None:
        progress = self._progress(job)

        def work() -> None:
            job.stage = "남은 말 받아쓰는 중"
            audio = session.finish()
            job.lines = self._corrected_lines(session.lines, job.use_terms)
            with self._jobs_lock:  # 화면이 재생·다시 변환에 쓸 녹음 (브라우저가 따로 쌓아 두지 않게 서버가 준다)
                self.live_audio_kept[job.id] = _to_int16(audio)
                while len(self.live_audio_kept) > MAX_LIVE_AUDIO_KEPT:
                    self.live_audio_kept.popitem(last=False)
            progress("다른 작업이 끝나기를 기다리는 중")
            result = self.pipeline.attribute(
                audio, session.words, options, progress=progress, timings={"transcribe": session.transcribe_seconds}
            )
            if session.errors:
                lost = f"받아쓰기에 실패한 조각 {len(session.errors)}개(글자 없이 소리만 남음)"
                result = replace(result, warnings=[*result.warnings, "\n".join([lost, *session.errors])])
            job.raw, job.result = result, self._corrected(result, job.use_terms)

        self._finish(job, work)

    def _keep_file_audio(self, job: Job, audio: np.ndarray) -> None:
        samples = _to_int16(audio)
        with self._jobs_lock:
            kept = self.file_audio_kept
            kept[job.id] = samples
            while len(kept) > 1 and sum(a.nbytes for a in kept.values()) > MAX_FILE_AUDIO_BYTES:
                kept.popitem(last=False)

    @stay_awake()
    def _run(self, job: Job, upload: Path, options: Any) -> None:
        from wav2txt.audio import load_audio

        progress = self._progress(job)

        def work() -> None:
            self._wait_for_turn(progress)
            try:
                progress("오디오 읽는 중")
                audio = load_audio(upload)
                self.drop_upload_folder(upload.parent)  # 소리를 읽었으면 원본은 필요 없다(디스크 바로 비움)
                progress("받아쓰기 준비 중")
                result = self.pipeline.run(audio, options, progress=progress)
                self._keep_file_audio(job, audio)
                job.raw, job.result = result, self._corrected(result, job.use_terms)
            finally:
                self._file_turn.release()

        try:
            self._finish(job, work)
        finally:
            self.drop_upload_folder(upload.parent)


def make_handler(app: App, allowed_hosts: frozenset[str] | None = LOOPBACK_HOSTS) -> type[BaseHTTPRequestHandler]:
    """allowed_hosts가 None이면(--host로 네트워크에 연 경우) Host 이름은 확인하지 않는다. Origin 확인은 항상 한다."""
    editable = allowed_hosts is not None  # 네트워크에 연 서버에서는 누구나 사전을 바꿀 수 있게 되므로 막는다
    index_file = resources.files("wav2txt.ui").joinpath("index.html")
    help_file = resources.files("wav2txt.ui").joinpath("help.html")

    class Handler(BaseHTTPRequestHandler):
        server_version = "wav2txt-ui"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # 화면이 되풀이해 묻는 것(GET /api/info, /api/jobs, /api/jobs/<id>, /api/summary/<id>)과 마이크 소리(POST /api/live/<id>/audio)
            # 로그는 너무 많아 생략한다.
            # send_error()는 args에 HTTPStatus를 넘기므로 문자열로 바꿔서 확인한다.
            line = str(args[0]) if args else ""
            if any(often in line for often in ("/api/info", "/api/jobs/", "GET /api/jobs?", "/api/summary/")) or ("/api/live/" in line and "/audio" in line):
                return
            sys.stderr.write(f"[ui] {format % args}\n")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            """파일을 조금씩 읽어 보낸다(긴 시험 녹음을 메모리에 통째로 올리지 않는다)."""
            with open(path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                shutil.copyfileobj(f, self.wfile, UPLOAD_READ_BYTES)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _discard_body(self, length: int) -> None:
            """본문을 받아서 버린다. 읽지 않고 답하면 연결이 끊겨 보내는 쪽(브라우저)이 답을 읽지 못한다."""
            while length > 0 and (chunk := self.rfile.read(min(UPLOAD_READ_BYTES, length))):
                length -= len(chunk)

        def _too_large(self, length: int, message: str) -> None:
            self._discard_body(length)
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": message})

        def _upload_not_saved(self, left: int, err: OSError) -> None:
            """디스크가 가득 찼거나 임시 폴더에 쓸 수 없다. 답 없이 끊으면 화면에는 서버 연결 실패로 보인다."""
            self._discard_body(left)
            self._json(HTTPStatus.INSUFFICIENT_STORAGE, {"error": f"서버가 파일을 저장하지 못했습니다. 디스크 공간을 확인하세요 ({err.strerror})"})

        def _refuse_foreign(self, post: bool) -> bool:
            """다른 사이트에서 온 요청이면 403으로 답하고 True.

            - Host가 이 컴퓨터 이름이 아니면 거절: 외부 웹페이지가 DNS 리바인딩으로 이 서버의 대본을 읽어 가지 못하게.
            - POST에 다른 사이트의 Origin이 붙어 있으면 거절: 다른 웹사이트가 몰래 변환·녹음 요청을 보내지 못하게.
            """
            host = self.headers.get("Host") or ""
            if allowed_hosts is not None and (urlsplit(f"//{host}").hostname or "") not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "이 컴퓨터 주소(127.0.0.1, localhost)로만 접속할 수 있습니다"})
                return True
            origin = self.headers.get("Origin")
            if post and origin is not None and origin.lower() != f"http://{host}".lower():
                self._json(HTTPStatus.FORBIDDEN, {"error": "다른 사이트에서 온 요청은 받지 않습니다"})
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            if self._refuse_foreign(post=False):
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, index_file.read_bytes(), "text/html; charset=utf-8")
            elif path in ("/help", "/help.html"):
                self._send(HTTPStatus.OK, help_file.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(
                    HTTPStatus.OK,
                    {**app.info, "terms": app.terms_state(editable=False)["count"], "references": editable and app.references_dir is not None,
                     "results_days": app.results.days if app.results is not None else None,
                     "model_status": app.model_status, "model_error": app.model_error},
                )
            elif path == "/api/terms":
                self._json(HTTPStatus.OK, app.terms_state(editable))
            elif path == "/api/summary":
                self._json(HTTPStatus.OK, app.summary_state())
            elif path.startswith("/api/summary/"):
                self._summary_json(HTTPStatus.OK, app.summaries.get(path.rsplit("/", 1)[-1]))
            elif path == "/api/jobs.zip":
                ids = parse_qs(urlparse(self.path).query).get("ids", [""])[0].split(",")
                packed = app.transcripts_zip(ids[:MAX_JOBS_LISTED])
                if packed is None:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "받을 대본이 없습니다"})
                else:
                    self._send(HTTPStatus.OK, packed, "application/zip")
            elif path == "/api/jobs":
                ids = parse_qs(urlparse(self.path).query).get("ids", [""])[0].split(",")
                self._json(HTTPStatus.OK, {"jobs": app.recent_jobs(ids[:MAX_JOBS_LISTED])})
            elif path == "/api/testsets":
                self._json(HTTPStatus.OK, {"testsets": list_testsets(app.testsets_dir)})
            elif path.startswith("/api/testsets/") and path.endswith("/audio.wav"):
                name = unquote(path[len("/api/testsets/") : -len("/audio.wav")])
                audio = app.testset_audio(name)
                if audio is None:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "시험 녹음을 찾을 수 없습니다"})
                else:
                    self._send_file(audio, "audio/wav")
            elif path.startswith("/api/jobs/") and path.endswith("/recording.wav"):
                wav = app.recording_wav(path.split("/")[3])
                if wav is None:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "녹음을 찾을 수 없습니다"})
                else:
                    self._send(HTTPStatus.OK, wav, "audio/wav")
            elif path.startswith("/api/jobs/"):
                self._job_json(HTTPStatus.OK, app.job(path.rsplit("/", 1)[-1]))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "없는 주소입니다"})

        def do_POST(self) -> None:  # noqa: N802
            if self._refuse_foreign(post=True):
                return
            url = urlparse(self.path)
            if url.path == "/api/live" or url.path.startswith("/api/live/"):
                self._live(url)
                return
            if url.path == "/api/terms":
                self._save_terms()
                return
            if url.path == "/api/summary":
                self._start_summary(parse_qs(url.query))
                return
            parts = url.path.split("/")  # ["", "api", "jobs", <id>, "cancel" | "terms" | "names" | "lines" | "reference" | "speakers" | "delete"]
            if len(parts) == 5 and parts[2] == "summary" and parts[4] == "cancel":
                self._summary_json(HTTPStatus.ACCEPTED, app.cancel_summary(parts[3]))
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "terms":
                try:
                    self._job_json(HTTPStatus.OK, app.reapply_terms(parts[3], parse_qs(url.query)))
                except ValueError as err:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "names":
                self._change_job(parts[3], app.set_names, MAX_CHANGE_BYTES)
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "reference":
                self._save_reference(parts[3], parse_qs(url.query).get("replace") == ["on"])
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "lines":
                self._change_job(parts[3], app.edit_line, MAX_CHANGE_BYTES)
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "speakers":
                try:
                    self._job_json(HTTPStatus.ACCEPTED, app.split_again(parts[3], parse_qs(url.query)))
                except EditsWouldBeLost as err:
                    self._json(HTTPStatus.CONFLICT, {"error": str(err)})
                except ValueError as err:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "delete":
                self._delete_job(parts[3])
                return
            if len(parts) == 5 and parts[2] == "jobs" and parts[4] == "cancel":
                self._job_json(HTTPStatus.ACCEPTED, app.cancel_job(parts[3]))
                return
            if url.path != "/api/jobs":
                self._json(HTTPStatus.NOT_FOUND, {"error": "없는 주소입니다"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "오디오 파일이 비어 있습니다"})
                return
            if length > MAX_UPLOAD_BYTES:
                self._too_large(length, "파일이 너무 큽니다 (최대 4GB)")
                return
            try:  # 기다리는 작업이 많으면 파일을 저장하지 않고 거절한다
                app.check_capacity()
            except ValueError as err:
                self._discard_body(length)
                self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(err)})
                return
            filename = unquote(self.headers.get("X-Filename") or "audio.wav")
            left = length
            try:
                folder = app.new_upload_folder()
            except OSError as err:
                self._upload_not_saved(left, err)
                return
            # 확장자는 afconvert가 형식을 알아보는 힌트로만 쓴다 (파일 이름 자체는 경로에 쓰지 않는다)
            suffix = Path(filename).suffix
            upload = folder / ("input" + (suffix if suffix[1:].isalnum() and len(suffix) <= 6 else ""))
            try:
                with open(upload, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(UPLOAD_READ_BYTES, left))
                        if not chunk:
                            raise ValueError("파일을 끝까지 받지 못했습니다")
                        left -= len(chunk)
                        f.write(chunk)
                job = app.submit(upload, filename, parse_qs(url.query))
            except ValueError as err:
                app.drop_upload_folder(folder)
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                return
            except BaseException as err:
                app.drop_upload_folder(folder)
                if not isinstance(err, OSError) or isinstance(err, ConnectionError):  # 보내던 쪽이 끊었으면 답할 곳이 없다
                    raise
                self._upload_not_saved(left, err)
                return
            self._json(HTTPStatus.ACCEPTED, job.to_json())

        def _job_json(self, status: int, job: Job | None) -> None:
            if job is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "작업을 찾을 수 없습니다"})
            else:
                self._json(status, job.to_json())

        def _change_job(self, job_id: str, change: Any, limit: int) -> None:
            """본문을 change(작업 id, 본문)에 넘기고 바뀐 작업으로 답한다."""
            length = int(self.headers.get("Content-Length") or 0)
            if length > limit:
                self._too_large(length, "요청이 너무 큽니다")
                return
            body = self.rfile.read(length) if length > 0 else b""
            try:
                self._job_json(HTTPStatus.OK, change(job_id, body))
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})

        def _delete_job(self, job_id: str) -> None:
            try:
                found = app.delete_job(job_id)
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            except OSError as err:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"결과를 지우지 못했습니다: {err.strerror or err}"})
            else:
                self._json(HTTPStatus.OK if found else HTTPStatus.NOT_FOUND, {"deleted": True} if found else {"error": "작업을 찾을 수 없습니다"})

        def _save_reference(self, job_id: str, replace_saved: bool) -> None:
            if not editable or app.references_dir is None:
                self._json(HTTPStatus.FORBIDDEN, {"error": "정답 원고를 저장하려면 이 컴퓨터에서 wav2txt-ui --references로 켜세요"})
                return
            try:
                folder = app.save_reference(job_id, replace_saved)
            except ReferenceExists as err:
                self._json(HTTPStatus.CONFLICT, {"error": str(err)})
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            except OSError as err:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"정답 원고를 저장하지 못했습니다: {err.strerror or err}"})
            else:
                if folder is None:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "작업을 찾을 수 없습니다"})
                else:
                    self._json(HTTPStatus.OK, {"name": folder.name, "folder": str(folder)})

        def _save_terms(self) -> None:
            from wav2txt.terms import TermsConflict

            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_TERMS_BYTES:
                self._too_large(length, "용어 사전이 너무 큽니다 (최대 16MB)")
                return
            body = self.rfile.read(length) if length > 0 else b""
            if not editable:
                self._json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "네트워크에 연 서버에서는 화면에서 사전을 바꿀 수 없습니다. 서버의 사전 파일을 직접 고치세요"},
                )
                return
            try:
                self._json(HTTPStatus.OK, app.save_terms(body))
            except TermsConflict as err:
                self._json(HTTPStatus.CONFLICT, {"error": str(err)})
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})

        def _summary_json(self, status: int, job: SummaryJob | None) -> None:
            if job is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "요약을 찾을 수 없습니다"})
            else:
                self._json(status, job.to_json())

        def _start_summary(self, query: dict[str, list[str]]) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_SUMMARY_BYTES:
                self._too_large(length, "요약할 대본이 너무 깁니다 (최대 4MB)")
                return
            body = self.rfile.read(length) if length > 0 else b""
            try:
                self._summary_json(HTTPStatus.ACCEPTED, app.start_summary(body.decode("utf-8"), *(query.get(name, [None])[0] for name in ("model", "job"))))
            except TooBusy as err:
                self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(err)})
            except UnicodeDecodeError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "대본의 글자를 읽을 수 없습니다 (UTF-8이 아님)"})
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})

        def _live(self, url: Any) -> None:
            parts = url.path.split("/")  # ["", "api", "live", <id>, <action>]
            query = parse_qs(url.query)
            try:
                if len(parts) == 3:
                    self._json(HTTPStatus.CREATED, {"id": app.start_live(query)})
                elif len(parts) == 5 and parts[4] == "audio":
                    length = int(self.headers.get("Content-Length") or 0)
                    if length > MAX_LIVE_CHUNK_BYTES:
                        self._too_large(length, "한 번에 보낸 소리가 너무 깁니다")
                        return
                    data = self.rfile.read(length) if length > 0 else b""
                    start, shown = (int(query[name][0]) if name in query else None for name in ("from", "lines"))
                    reply = app.live_audio(parts[3], data, int(query.get("rate", [SAMPLE_RATE])[0]), start, shown)
                    if reply is None:
                        self._json(HTTPStatus.NOT_FOUND, {"error": "녹음을 찾을 수 없습니다"})
                    else:
                        self._json(HTTPStatus.OK, reply)
                elif len(parts) == 5 and parts[4] == "finish":
                    job = app.finish_live(parts[3])
                    if job is None:
                        self._json(HTTPStatus.NOT_FOUND, {"error": "녹음을 찾을 수 없습니다"})
                    else:
                        self._json(HTTPStatus.ACCEPTED, job.to_json())
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "없는 주소입니다"})
            except ValueError as err:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            except Exception as err:  # noqa: BLE001  응답 없이 끊으면 브라우저가 같은 소리를 다시 보낸다
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(err).__name__}: {err}"})

    return Handler


def model_info(model_dir: Path) -> dict[str, Any]:
    revisions_file = model_dir / "REVISIONS.json"
    revisions = json.loads(revisions_file.read_text(encoding="utf-8")) if revisions_file.is_file() else {}
    return {"model_dir": str(model_dir), "models": revisions}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wav2txt-ui", description="wav2txt 로컬 테스트 UI (오프라인)")
    parser.add_argument("--model-dir", help="오프라인 번들의 models 폴더 (기본: $WAV2TXT_MODEL_DIR 또는 ./models)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--host", default="127.0.0.1", help="기본값은 이 컴퓨터에서만 접속 가능")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    parser.add_argument(
        "--testsets",
        help=f"화면에서 고를 시험 녹음 폴더 (기본: ${TESTSETS_ENV} 또는 ./samples/testsets가 있으면 사용)",
    )
    parser.add_argument(
        "--terms", help="업무 용어 교정 사전 파일 (기본: $WAV2TXT_TERMS 또는 모델 폴더 옆 terms.txt, 쓰지 않으려면 none)"
    )
    parser.add_argument(
        "--references", nargs="?", const=DEFAULT_DIR, type=Path, metavar="DIR",
        help=f"듣고 고친 대본과 그 녹음을 정답 원고로 저장하는 단추를 보인다 (폴더를 적지 않으면 {DEFAULT_DIR}). 정확도를 잴 때만 쓴다",
    )
    parser.add_argument(
        "--results", metavar="DIR",
        help=f"끝난 대본·요약을 {KEEP_DAYS}일 동안 남길 폴더 (기본: $WAV2TXT_RESULTS 또는 모델 폴더 옆 results, 남기지 않으려면 none). 소리는 남기지 않는다",
    )
    add_summary_options(parser)
    args = parser.parse_args(argv)

    block_network()  # 외부로 나가는 연결 시도 차단 (서버의 접속 받기는 영향 없음)

    model_dir = resolve_model_dir(args.model_dir)
    try:
        paths = find_models(model_dir)
    except ModelsNotFoundError as err:
        print(err, file=sys.stderr)
        return 2

    try:
        summarizer = Summarizer(args.ollama_url, args.summary_model)
    except SummaryError as err:
        print(err, file=sys.stderr)
        return 2

    from wav2txt.pipeline import Wav2TxtPipeline
    from wav2txt.terms import TermsError, TermsStore, load_terms, resolve_terms

    try:
        terms = load_terms(args.terms, model_dir)
    except TermsError as err:
        print(err, file=sys.stderr)
        return 2
    terms_path, _ = resolve_terms(args.terms, model_dir)
    store = TermsStore(terms_path) if terms_path is not None else None
    results_dir, chosen = resolve_results_dir(args.results, model_dir)
    results = ResultStore(results_dir) if results_dir is not None else None
    if results is not None:
        try:
            results.prepare()
        except OSError as err:
            print(f"[ui] 결과를 남길 폴더를 쓸 수 없습니다: {results_dir} ({err.strerror or err})", file=sys.stderr)
            if chosen:
                return 2
            results = None  # 기본 폴더를 쓸 수 없으면 전처럼 메모리에만 둔다
    # 용어는 서버(App)가 고친다: 화면에서 사전을 바꾸면 끝난 대본에도 다시 적용할 수 있게 고치기 전 결과를 남겨 둔다
    pipeline = Wav2TxtPipeline(paths, device=args.device)
    try:
        runtime = pipeline.runtime  # 이 컴퓨터의 장치·정밀도를 알아낸다
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 2
    testsets_dir = resolve_testsets_dir(args.testsets)
    from wav2txt.audio import find_converter

    converter = find_converter()
    info = {
        **model_info(model_dir),
        "device": runtime.summary(),
        "runtime": runtime.as_dict(),
        "converter": converter is not None,
        "converter_name": converter.name if converter else None,
    }
    print(
        f"[ui] 장치: {runtime.summary()} · 오디오 변환: {converter.name if converter else '없음(WAV만)'}"
        + (f" · 용어 사전 {len(terms)}개: {terms.source}" if terms else ""),
        file=sys.stderr,
    )
    app = App(pipeline, info, testsets_dir, store, summarizer, args.references, results)
    if results is not None:
        print(f"[ui] 대본과 요약을 {results.days}일 동안 남기는 폴더(소리는 남기지 않음): {results_dir}", file=sys.stderr)
    if testsets_dir is not None:
        print(f"[ui] 시험 녹음 {len(list_testsets(testsets_dir))}개: {testsets_dir}", file=sys.stderr)

    loopback = args.host in ("127.0.0.1", "localhost", "::1")
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(app, LOOPBACK_HOSTS if loopback else None))
    except OSError as err:
        if err.errno == errno.EADDRINUSE:
            print(f"[ui] {args.port}번 포트를 다른 프로그램이 쓰고 있습니다 (이미 켜 둔 wav2txt-ui일 수 있습니다). "
                  f"--port {args.port + 1}처럼 다른 번호로 실행하세요.", file=sys.stderr)
        else:
            print(f"[ui] {args.host}:{args.port}로 서버를 열지 못했습니다: {err}", file=sys.stderr)
        return 2
    threading.Thread(target=app.preload, daemon=True).start()
    threading.Thread(target=app.drop_old_results, daemon=True).start()
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{server.server_port}"
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[ui] 주의: {args.host}로 열면 같은 네트워크의 다른 컴퓨터도 접속할 수 있습니다.", file=sys.stderr)
    print(f"[ui] 테스트 UI: {url}  (종료: Ctrl+C)", file=sys.stderr)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    previous = signal.signal(signal.SIGTERM, _stop)  # kill로 끝낼 때도 Ctrl+C처럼 정리하고 끝낸다
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
        signal.signal(signal.SIGTERM, previous)
    return 0


def _stop(*_: Any) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())
