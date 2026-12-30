"""여러 녹음을 변환한 결과를 HTML 한 파일로 만든다: 걸린 시간, 확인할 곳, 할 일, 녹음마다의 요약.

글과 색은 report.html이 틀을 갖고, 여기서는 숫자와 조각을 만들어 끼운다. 바깥 주소를 쓰지 않으며, 대본·요약·녹음으로 가는
링크는 보고서 자리에서 본 상대 경로라 폴더째 옮겨도 열린다. 대화 내용이 들어가므로 대본과 같이 다뤄야 한다.

녹음마다 다시 저장하고, 적은 내용을 되읽을 수 있게 함께 담아 둔다. 도중에 멈춰도 끝난 녹음은 남고, 이어서 변환하면 한 보고서가 된다.
"""

from __future__ import annotations

import datetime
import html
import json
import os
import re
import unicodedata
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

from wav2txt.checks import Check, Place, count_places, doubts, find_checks, summary_checks
from wav2txt.files import write_whole
from wav2txt.models import Utterance
from wav2txt.pipeline import Result
from wav2txt.render import speaker_names, spoken_lines, strip_labels
from wav2txt.summary import AGENT_TODO, CUSTOMER_TODO, CUT_NOTE, TODO, read_sections, summary_path

TEMPLATE = Path(__file__).with_name("report.html")
MAX_WORDS = 30  # 들어 볼 자리에 적는 말은 이만큼만 보여 준다(글자)
MANY = 15  # 녹음이 이보다 많으면 목록이 한 화면을 넘는다
LOADED = 0.5  # 요약 모델을 불러오는 시간이 이보다 짧으면 이미 올라와 있던 것으로 보고 따로 적지 않는다(초)

# 단계의 (이름, 색). 색은 report.html의 .s1~.s3
_ASR, _DIARIZE, _SUMMARY = ("받아쓰기", "s1"), ("화자 분리", "s2"), ("요약", "s3")
_ICONS = {
    "open": "M6 3.5H3.5v9h9V10M9 3.5h3.5V7M12.2 3.8 7.5 8.5",
    "play": "M5.5 3.8v8.4L12 8z",
    "todo": "M8 3a5 5 0 1 0 0 10A5 5 0 0 0 8 3",
    "flag": "M8 2.6 14 13H2zM8 6.6v3M8 11.2v.1",
    "go": "M6 3.5 10.5 8 6 12.5",
    "lock": "M4 7.5h8v5.5H4zM5.7 7.5V5.6a2.3 2.3 0 0 1 4.6 0v1.9",
}


@dataclass
class Recording:
    """보고서에 적을 녹음 하나. 변환하지 못했으면 error에 까닭만 있다."""

    source: Path
    transcript: Path | None = None
    audio: float = 0.0  # 녹음 길이(초). 전에 만든 대본만 있으면 모른다(0)
    speakers: int = 0
    lines: int = 0
    words: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    took: float = 0.0  # 읽기부터 한 번 더 듣기까지(초). 처음 모델 불러오기도 들어 있다
    found: list[Check] = field(default_factory=list)  # 대본에서 확인할 것
    unsure: list[Place] = field(default_factory=list)
    overlaps: list[Place] = field(default_factory=list)
    summary: str = ""
    summary_path: Path | None = None
    doubts_in_summary: list[Check] = field(default_factory=list)
    summary_took: float = 0.0
    summary_load: float = 0.0  # summary_took 가운데 요약 모델을 불러온 시간
    error: str = ""
    summary_error: str = ""
    earlier: bool = False  # 전에 만든 대본에서 읽은 것. 확인할 곳과 걸린 시간을 모른다

    @classmethod
    def converted(
        cls, source: Path, transcript: Path, result: Result, lines: Sequence[Utterance], one_speaker_expected: bool = False, **more
    ) -> Recording:
        """방금 변환한 녹음. lines는 화자 이름까지 정해 대본에 적은 발화들이다."""
        return cls(
            source, transcript, result.duration, len({u.speaker for u in lines}), len(lines), len(result.words), dict(result.timings),
            found=find_checks(result, lines, one_speaker_expected),
            unsure=[Place(d.start, d.text, around=d.around) for d in doubts(lines) if not d.number and d.start not in (result.second or {})],
            overlaps=[Place(u.start) for u in lines if u.overlap], **more,
        )

    @classmethod
    def from_transcript(cls, source: Path, transcript: Path) -> Recording:
        """대본 TXT만 남은 녹음."""
        text = _text_in(transcript)
        made = cls(source, transcript, speakers=len(speaker_names(text)), lines=len(spoken_lines(text)), words=len(strip_labels(text).split()), earlier=True)
        path = summary_path(transcript)
        # 대본보다 먼저 만든 요약은 그 전 대본의 것이다 (모두 다시 변환하다 요약하기 전에 멈췄을 때)
        if (summary := _text_in(path)) and path.stat().st_mtime >= transcript.stat().st_mtime:
            made.add_summary(summary, path, text)
        return made

    def add_summary(self, summary: str, path: Path, transcript: str) -> None:
        self.summary, self.summary_path, self.summary_error = summary, path, ""
        self.doubts_in_summary = summary_checks(summary, transcript)
        self.__dict__.pop("sections", None)

    def _time(self, *steps: str) -> float:
        return sum(self.timings.get(step, 0.0) for step in steps)

    @property
    def name(self) -> str:
        return unicodedata.normalize("NFC", self.source.stem)

    @property
    def load(self) -> float:
        return self._time("load_asr", "load_diarization")

    @property
    def again(self) -> float:
        return self._time("again")

    @property
    def steps(self) -> list[tuple[tuple[str, str], float]]:
        summary = max(0.0, self.summary_took - self.summary_load)
        return [(_ASR, self._time("transcribe", "again")), (_DIARIZE, self._time("diarize")), (_SUMMARY, summary)]

    @property
    def timed(self) -> bool:
        return self.took > 0 and not self.error

    @property
    def seconds_taken(self) -> float:
        """이 녹음에 걸린 시간. 모델을 불러온 시간은 뺀다(첫 녹음만 느려 보이지 않게)."""
        return max(0.0, self.took - self.load) + self.steps[2][1]

    @cached_property
    def sections(self) -> dict[str, list[str]]:
        return read_sections(self.summary)

    @property
    def checks(self) -> list[Check]:
        if self.error:
            return [Check("변환 실패", "이 녹음은 대본을 만들지 못했습니다.", self.error)]
        checks = []
        if self.summary.endswith(CUT_NOTE):
            checks.append(Check("요약이 중간에 멈춤", "요약이 너무 길어 끝까지 쓰지 못했습니다."))
        if self.summary_error:
            checks.append(Check("요약 실패", "대본은 있습니다. 같은 명령에 --resume을 붙이면 요약만 다시 만듭니다.", self.summary_error))
        return checks + self.found + self.doubts_in_summary

    @property
    def places(self) -> int:
        return count_places(self.checks)

    def todo(self, *titles: str) -> list[str]:
        return [line for title in titles for line in self.sections.get(title, [])]

    # ---------- 보고서에 담아 두었다가 이어서 변환할 때 되읽기 ----------
    def packed(self, folder: Path) -> dict:
        """경로는 보고서가 있는 폴더에서 본 것으로 적는다(폴더째 옮겨도 맞게). 요약은 옆에 파일이 있으므로 넣지 않는다."""
        kept = {name: value for name, value in asdict(self).items() if value and name != "summary"}
        return kept | {name: os.path.relpath(path.absolute(), folder) for name in _PATHS if (path := getattr(self, name)) is not None}

    @classmethod
    def unpacked(cls, kept: dict, folder: Path) -> Recording:
        def places(rows: list[dict]) -> list[Place]:
            return [Place(**row) for row in rows]

        def checks(rows: list[dict]) -> list[Check]:
            return [Check(**{**row, "places": tuple(places(row["places"]))}) for row in rows]

        read = {"found": checks, "doubts_in_summary": checks, "unsure": places, "overlaps": places}
        read |= dict.fromkeys(_PATHS, lambda path: Path(os.path.normpath(folder / path)))
        made = cls(**{name: read[name](value) if name in read else value for name, value in kept.items()})
        made.summary = _text_in(made.summary_path) if made.summary_path else ""
        if not made.summary:
            made.summary_path, made.doubts_in_summary = None, []
        return made


_PATHS = ("source", "transcript", "summary_path")
_SAVED = re.compile(r'<script type="application/json" id="saved">(.*?)</script>', re.S)


def _text_in(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace").strip("\n")
    except OSError:
        return ""


@dataclass
class Report:
    path: Path
    recordings: list[Recording]
    total_seconds: float
    notes: Sequence[tuple[str, str]] = ()  # 맨 아래에 작게 적는 사실과 그 풀이
    made: datetime.date = field(default_factory=datetime.date.today)
    planned: int = 0  # 변환하려던 녹음의 수. 이보다 적게 들었으면 도중에 멈춘 것이다
    summarize: bool = False  # 요약도 만들기로 했다

    @classmethod
    def saved(cls, path: Path) -> Report | None:
        """전에 저장한 보고서. 없거나 되읽을 수 없으면(앞선 판이 만든 것 등) None."""
        kept = _SAVED.search(_text_in(path))
        try:
            data = json.loads(kept[1]) if kept else {}
            if data.get("version") != 1:
                return None
            recordings = [Recording.unpacked(row, path.absolute().parent) for row in data["recordings"]]
            return cls(path, recordings, sum(r.took + r.summary_took for r in recordings), planned=data["planned"])
        except (ValueError, TypeError, KeyError, AttributeError):
            return None

    @property
    def unfinished(self) -> bool:
        return len(self.recordings) < self.planned

    @property
    def progress(self) -> str:
        """어디까지 했는지. 모두 마쳤으면 빈 글."""
        if self.unfinished:
            return f"{self.planned}개 가운데 {len(self.recordings)}개까지"
        asked = [r for r in self.recordings if r.lines] if self.summarize else []
        tried = sum(bool(r.summary or r.summary_error) for r in asked)
        return f"요약은 {len(asked)}개 가운데 {tried}개까지" if tried < len(asked) else ""

    @property
    def load(self) -> float:
        return sum(r.load for r in self.recordings)

    @property
    def summary_load(self) -> float:
        return sum(r.summary_load for r in self.recordings if r.summary_load >= LOADED)

    @property
    def taken(self) -> float:
        return max(0.0, self.total_seconds - self.load - self.summary_load)

    @property
    def places(self) -> int:
        return sum(r.places for r in self.recordings)

    def write(self) -> None:
        write_whole(self.path, self.html())

    def html(self) -> str:
        page = _Page(self)
        parts = page.parts()
        # 한 번에 바꾼다. 차례로 바꾸면 말 속에 든 '{{…}}'까지 바뀐다
        return re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], TEMPLATE.read_text(encoding="utf-8"))


# ---------- 글자로 적기 ----------
def spoken_time(seconds: float) -> str:
    """3725 → '1시간 2분 5초'. 1분이 안 되면 소수 한 자리까지."""
    if round(seconds) < 60 and seconds != int(seconds):
        return f"{seconds:.1f}초"
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    parts = [f"{value}{unit}" for value, unit in ((hours, "시간"), (minutes, "분"), (rest, "초")) if value]
    return " ".join(parts) or "0초"


def _clock(seconds: float) -> str:
    """재생 위치. 4:05, 1:02:05."""
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02}:{rest:02}" if minutes >= 60 else f"{minutes}:{rest:02}"


def _speed(audio: float, taken: float) -> str:
    if not audio or not taken:
        return "—"
    times = audio / taken
    return f"{int(times)}배" if times >= 10 else f"{times:.1f}배"


def _esc(text: object) -> str:
    # UTF-8이 아닌 파일 이름(리눅스)에는 저장할 수 없는 글자가 있다
    return html.escape(str(text).encode("utf-8", "replace").decode("utf-8"), quote=True)


def _short(text: str) -> str:
    return text if len(text) <= MAX_WORDS else f"{text[:MAX_WORDS - 1].rstrip()}…"


def _small_units(text: str) -> str:
    return re.sub(r"([가-힣]+)", r"<small>\1</small>", text)


def _icon(name: str) -> str:
    return f'<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="{_ICONS[name]}"/></svg>'


def _tip(value: str, more: str = "", rows: str = "") -> str:
    return f'data-v="{_esc(value)}"' + (f' data-m="{_esc(more)}"' if more else "") + (f' data-l="{_esc(rows)}"' if rows else "")


def _list(lines: Iterable[str], todo: bool = False) -> str:
    items = "".join(f"<li>{_icon('todo') if todo else ''}<span>{_esc(line)}</span></li>" for line in lines)
    return f'<ul class="todo">{items}</ul>' if todo else f"<ul>{items}</ul>"


class _Page:
    """보고서의 조각들. 이름은 report.html의 {{…}} 자리와 같다."""

    def __init__(self, report: Report) -> None:
        self.report, self.rows = report, report.recordings
        self.summarized = any(r.summary or r.summary_error for r in self.rows)
        self.longest = max((r.seconds_taken for r in self.rows), default=0.0) or 1.0
        # 상담 통화가 하나라도 있으면 상담원의 일을 앞세운다. 회의는 [결정과 할 일] 한 칸이다
        self.desk = any(AGENT_TODO in r.sections for r in self.rows)
        self.first_todo = (AGENT_TODO, TODO) if self.desk else (TODO,)

    def parts(self) -> dict[str, str]:
        need = [i for i, r in enumerate(self.rows, 1) if r.checks]
        folders = {r.source.absolute().parent for r in self.rows}
        folder = folders.pop() if len(folders) == 1 else self.report.path.absolute().parent
        tiles = [self._time_tile(), self._count_tile(), *([self._todo_tile()] if self.summarized else []), self._check_tile(need)]
        steps = [step for step in (_ASR, _DIARIZE, _SUMMARY) if self._step(step)]
        day = self.report.made
        kept = {"version": 1, "planned": self.report.planned, "recordings": [r.packed(self.report.path.absolute().parent) for r in self.rows]}
        return {
            "folder": _esc(unicodedata.normalize("NFC", folder.name)),
            "date": f"{day.year}년 {day.month}월 {day.day}일",
            "progress": f' <em class="flag">{progress}</em>' if (progress := self.report.progress) else "",
            "saved": json.dumps(kept).replace("<", "\\u003c"),
            "lock": _icon("lock"),
            "tiles": str(len(tiles)),
            "kpi": "\n".join(tiles),
            "first": str(need[0] if need else 1),
            "count": str(len(self.rows)),
            "long": " long" if len(self.rows) > MANY else "",
            "legend": "".join(f'<li><i class="{color}"></i>{name}</li>' for name, color in steps),
            "todo_head": "할 일" if self.summarized else "",
            "items": "\n".join(self._item(i, r) + "\n" + self._detail(i, r) for i, r in enumerate(self.rows, 1)),
            "table": self._table(),
            "times": self._times(),
            "notes": "".join(f'<span tabindex="0" {_tip(fact, why)}>{_esc(fact)}</span>' for fact, why in self.report.notes),
            "paper": "".join(f"<p>{_esc(fact)}: {_esc(why)}</p>" for fact, why in self.report.notes),
        }

    def _step(self, step: tuple[str, str]) -> float:
        return sum(seconds for r in self.rows for name, seconds in r.steps if name == step)

    @property
    def _audio(self) -> float:
        return sum(r.audio for r in self.rows)

    def _link(self, path: Path) -> str:
        """보고서가 있는 폴더에서 본 상대 주소."""
        return _esc(urllib.parse.quote(os.fsencode(os.path.relpath(path.absolute(), self.report.path.absolute().parent))))

    # ---------- 맨 위 숫자 ----------
    def _time_tile(self) -> str:
        taken, audio, load = self.report.taken, self._audio, self.report.load + self.report.summary_load
        share = taken / audio * 100 if audio else 0
        apart = f"모델 {load:.1f}초 별도" if load else ""
        more = f"음성 {spoken_time(audio)}의 {share:.0f}%" + (f" · 처음 모델 불러오기 {load:.1f}초 별도" if load else "")
        return (
            f'<div class="tile" tabindex="0" {_tip(f"{taken:.1f}초", more)}><div class="top"><span>걸린 시간</span>'
            f'<em class="pill">{_speed(audio, taken)} 빠름</em></div><strong>{_small_units(spoken_time(round(taken)) if taken >= 10 else spoken_time(taken))}</strong>'
            f'<div class="viz"><span class="track"><i class="s2" style="width:{min(share, 100):.2f}%"></i></span></div>'
            f'<div class="ft"><span>음성 {spoken_time(round(audio))}</span><span class="far">{apart}</span></div></div>'
        )

    def _count_tile(self) -> str:
        done, asked = sum(not r.error for r in self.rows), max(len(self.rows), self.report.planned)
        mean = f"{self.report.taken / max(sum(r.timed for r in self.rows), 1):.1f}초"
        ticks = "".join(f'<i class="{"bad" if r.error else "s2"}"></i>' for r in self.rows)
        return (
            f'<div class="tile" tabindex="0" {_tip(f"{done} / {asked}개", f"한 개에 평균 {mean}")}><div class="top"><span>변환한 녹음</span></div>'
            f'<strong>{done}<small> / {asked}개</small></strong><div class="viz"><span class="ticks">{ticks}</span></div>'
            f'<div class="ft"><span>평균 {mean}</span><span>실패 {len(self.rows) - done}</span></div></div>'
        )

    def _todo_tile(self) -> str:
        counts = [len(r.todo(*self.first_todo)) for r in self.rows]
        most = max(counts, default=0) or 1
        bars = "".join(f'<i class="{"s2" if n else "s0"}" style="height:{max(8, n / most * 100):.0f}%"></i>' for n in counts)
        foot = f"고객이 할 일 {sum(len(r.todo(CUSTOMER_TODO)) for r in self.rows)}건" if self.desk else f"녹음 {sum(map(bool, counts))}개"
        return (
            f'<div class="tile" tabindex="0" {_tip(f"{sum(counts)}건", "요약에 적힌 것을 센 수입니다. 요약은 모델이 쓴 글이라 대본에서 확인하세요.")}>'
            f'<div class="top"><span>{self.first_todo[0]}</span></div><strong>{sum(counts)}<small>건</small></strong>'
            f'<div class="viz"><span class="mini">{bars}</span></div><div class="ft"><span>{foot}</span></div></div>'
        )

    def _check_tile(self, need: list[int]) -> str:
        if not need:
            return (
                '<div class="tile"><div class="top"><span>확인할 곳</span></div><strong>0<small>곳</small></strong>'
                '<div class="viz"></div><div class="ft"><span>없음</span></div></div>'
            )
        kinds: Counter[str] = Counter()
        for check in (check for r in self.rows for check in r.checks):
            kinds[check.title] += max(1, len(check.places))
        counts = "|".join(f"{kind}:{n}곳:warm" for kind, n in kinds.most_common())
        return (
            f'<button class="tile warn" type="button" id="go" data-need="{" ".join(map(str, need))}" {_tip(f"{self.report.places}곳", rows=counts)}><span class="top"><span>확인할 곳</span>{_icon("flag")}</span>'
            f'<strong>{self.report.places}<small>곳</small></strong><span class="why">{"".join(f"<span>{_esc(kind)}</span>" for kind, _ in kinds.most_common())}</span>'
            f'<span class="ft"><span>녹음 {len(need)}개</span>{_icon("go")}</span></button>'
        )

    # ---------- 녹음 목록과 상세 ----------
    def _item(self, i: int, r: Recording) -> str:
        used = [(name, color, seconds) for (name, color), seconds in r.steps if seconds]
        bars = "".join(f'<i class="{color}" style="flex:{seconds:.2f} 1 0"></i>' for _, color, seconds in used)
        flag = ""
        if r.checks:
            bad = bool(r.error)
            flag = f'<em class="flag{" bad" if bad else ""}">{_icon("flag")}{"실패" if bad else f"확인 {r.places}"}</em>'
        time = '<span class="tm"><b class="mut">—</b></span>'
        if r.timed:
            tip = _tip(
                f"{r.seconds_taken:.1f}초", f"음성 {spoken_time(round(r.audio))} · {_speed(r.audio, r.seconds_taken)} 빠름",
                "|".join(f"{name}:{seconds:.1f}초:{color}" for name, color, seconds in used),
            )
            time = (
                f'<span class="tm" {tip}><span class="bar" aria-hidden="true"><span style="width:{r.seconds_taken / self.longest * 100:.2f}%">{bars}</span></span>'
                f"<b>{r.seconds_taken:.1f}<small>초</small></b></span>"
            )
        ours, theirs = r.todo(AGENT_TODO), r.todo(CUSTOMER_TODO, TODO)
        both = len(ours) + len(theirs)
        todo = '<span class="td"></span>'
        if self.summarized:
            split = _tip(f"할 일 {both}건", f"상담원 {len(ours)} · 고객 {len(theirs)}") if AGENT_TODO in r.sections and both else ""
            shown = (f"<b>{both}</b>" if ours else str(both)) if r.summary else "—"
            todo = f'<span class="td{"" if both else " mut"}" {split}><span class="sr">할 일 </span>{shown}</span>'
        under = (f"음성 {_clock(round(r.audio))}" if r.audio else "—") + (f"<span> · 할 일 {both}</span>" if both else "")
        return (
            f'<button class="item" type="button" id="r{i}" aria-controls="d{i}" aria-expanded="false" style="grid-row:{i + 1}"><span class="no">{i}</span>'
            f'<span class="nm"><span class="n1"><span>{_esc(r.name)}</span>{flag}</span><span class="n2">{under}</span></span>{todo}{time}</button>'
        )

    def _detail(self, i: int, r: Recording) -> str:
        files = [(r.transcript, "대본", "open"), (r.summary_path, "요약", "open"), (r.source, "녹음", "play")]
        opened = "이 보고서와 폴더들이 지금 자리에 있을 때 열립니다."
        buttons = "".join(
            f'<a class="btn" href="{self._link(path)}" target="_blank" rel="noopener" {_tip(f"{name} 열기", opened)}>{_icon(icon)}{name}</a>'
            for path, name, icon in files if path is not None
        )
        facts = [
            ("음성", _clock(round(r.audio)) if r.audio else "—"),
            ("화자", f"{r.speakers}명" if r.speakers else "—"),
            ("발화", f"{r.lines}줄" if r.lines else "—"),
            ("단어", f"{r.words:,}" if r.words else "—"),
            ("속도", _speed(r.audio, r.seconds_taken)),
        ]
        body = "".join(f"<div><dt>{name}</dt><dd>{_small_units(value)}</dd></div>" for name, value in facts)
        body = f'<dl class="facts">{body}</dl>'
        if r.earlier:
            body += '<p class="mut old">전에 만든 대본이라 걸린 시간과 확인할 곳은 모릅니다.</p>'
        if r.checks:
            body += f'<ul class="chk{" bad" if r.error else ""}">{"".join(self._check(r, check) for check in r.checks)}</ul>'
        todos = {AGENT_TODO, CUSTOMER_TODO, TODO}
        titles = list(r.sections)
        order = titles[:1] + [t for t in titles[1:] if t in todos] + [t for t in titles[1:] if t not in todos]
        for n, title in enumerate(order):  # 무슨 일인지 → 할 일 → 나머지
            lines = [line for line in r.sections[title] if line != CUT_NOTE]
            count = f"<span>{len(lines)}</span>" if title in todos else ""
            if not lines:
                inside = '<p class="mut">없음</p>'
            else:
                inside = f'<p class="lead">{_esc(" ".join(lines))}</p>' if n == 0 else _list(lines, title in todos)
            body += f"<section><h4>{_esc(title)}{count}</h4>{inside}</section>"
        body += self._more(r, "자신 없는 말", r.unsure) + self._more(r, "말이 겹친 곳", r.overlaps)
        return (
            f'<article class="detail" id="d{i}" aria-label="{_esc(r.name)}"><header><h3><span>{i}</span>{_esc(r.name)}</h3>'
            f'<div class="files">{buttons}</div></header>{body}</article>'
        )

    def _place(self, r: Recording, place: Place) -> str:
        if place.at is None:
            return f'<span class="chip">{_esc(place.text)}</span>'
        at = _clock(place.at)
        words = [_short(place.text)] if place.text else []
        if place.again is not None:
            words += ["또는", _short(place.again) or "말 없음"]
        return (  # 말이 시작하기 조금 앞에서 들려준다
            f'<a class="btn" href="{self._link(r.source)}#t={max(0, int(place.at) - 1)}" target="_blank" rel="noopener" '
            f'aria-label="{_esc(" ".join([f"{at}부터 듣기", *words]))}" {_tip(f"{at}부터 듣기", place.around) if place.around else ""}>'
            f'{_icon("play")}{at}{"".join(f"<span>{_esc(word)}</span>" for word in words)}</a>'
        )

    def _check(self, r: Recording, check: Check) -> str:
        places = "".join(self._place(r, place) for place in check.places)
        return (
            f'<li data-why="{_esc(check.why)}">{_icon("flag")}<b tabindex="0" {_tip(check.title, check.why)}>{_esc(check.title)}</b>'
            + (f"<span>{_esc(check.fact)}</span>" if check.fact else "") + (f'<span class="at">{places}</span>' if places else "") + "</li>"
        )

    def _more(self, r: Recording, title: str, places: list[Place]) -> str:
        """확인을 재촉하지 않고 접어 두는 자리들."""
        if not places:
            return ""
        buttons = "".join(self._place(r, place) for place in places)
        return f'<details><summary>{title}<span>{len(places)}</span></summary><span class="at">{buttons}</span></details>'

    # ---------- 표와 시간 ----------
    def _table(self) -> str:
        summary = bool(self._step(_SUMMARY))
        heads = ["녹음", "길이", "화자", "발화", "단어", "받아쓰기", "화자 분리", *(["요약"] if summary else []), "합계(초)", "속도"]

        def row(name: str, audio: float, speakers: str, lines: int, words: int, steps: Sequence[float], taken: float) -> str:
            seconds = [f"{s:.1f}" if s else "—" for s in (steps if summary else steps[:2])]
            cells = [_clock(round(audio)) if audio else "—", speakers, f"{lines:,}" if lines else "—", f"{words:,}" if words else "—", *seconds]
            total = f'<td class="k">{f"{taken:.1f}" if taken else "—"}</td><td>{_speed(audio, taken)}</td>'
            return f'<th scope="row">{_esc(name)}</th>{"".join(f"<td>{cell}</td>" for cell in cells)}{total}'

        body = "".join(
            f"<tr>{row(r.name, r.audio, str(r.speakers or '—'), r.lines, r.words, [s for _, s in r.steps], r.seconds_taken)}</tr>"
            for r in self.rows
        )
        foot = row(
            "합계", self._audio, "", sum(r.lines for r in self.rows), sum(r.words for r in self.rows),
            [self._step(step) for step in (_ASR, _DIARIZE, _SUMMARY)], sum(r.seconds_taken for r in self.rows),
        )
        foot = f'<tr class="sum">{foot}</tr>'
        if load := self.report.load + self.report.summary_load:
            foot += f'<tr class="apart"><th scope="row">처음 모델 불러오기 · 별도</th>{"<td></td>" * (len(heads) - 3)}<td>{load:.1f}</td><td></td></tr>'
        head = "".join(f'<th scope="col">{name}</th>' for name in heads)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody><tfoot>{foot}</tfoot></table>"

    @staticmethod
    def _bar(parts: list[tuple[str, str, float, str]]) -> str:
        """이어 붙인 막대와 그 아래 (이름, 시간, 작은 글)들."""
        bars = "".join(
            f'<i class="{color}" tabindex="0" style="flex:{seconds:.2f} 1 0" {_tip(spoken_time(seconds), f"{name} · {note}")}></i>'
            for name, color, seconds, note in parts
        )
        names = "".join(
            f'<li><span><i class="{color}"></i>{name}</span><b>{_small_units(spoken_time(seconds))}</b><small>{note}</small></li>'
            for name, color, seconds, note in parts
        )
        return f'<div class="seg tall">{bars}</div><ul class="lg grid">{names}</ul>'

    def _times(self) -> str:
        taken, load, summary_load = self.report.taken, self.report.load, self.report.summary_load
        steps = [(*step, self._step(step)) for step in (_ASR, _DIARIZE, _SUMMARY)]
        steps.append(("파일 읽기 등", "s9", max(0.0, taken - sum(seconds for *_, seconds in steps))))
        shares = [(name, color, seconds, f"{seconds / taken * 100:.0f}%") for name, color, seconds in steps if taken and seconds >= 0.05]
        if (again := sum(r.again for r in self.rows)) and shares and shares[0][0] == _ASR[0]:
            shares[0] = (*shares[0][:3], f"{shares[0][3]} · 다시 듣기 {spoken_time(again)} 포함")

        def times(count: int) -> str:
            return "한 번만" if count < 2 else f"{count}번"

        # 이어서 변환하면 모델을 다시 불러온다. 요약 모델은 쉬는 동안 Ollama가 내려놓아도 다시 불러온다
        loads = [
            ("받아쓰기 · 화자 분리", "s0", load, times(sum(r.load > 0 for r in self.rows))),
            ("요약", "s9", summary_load, times(sum(r.summary_load >= LOADED for r in self.rows))),
        ]
        loads = [part for part in loads if part[2]]
        once = ""
        if loads:
            whole = _tip(spoken_time(self.report.total_seconds), "모델 불러오기까지 모두 넣은 시간. 컴퓨터를 켠 뒤 처음에는 더 걸릴 수 있습니다.")
            once = (
                f'<section class="card c5"><div class="ch"><h2>처음 모델 불러오기</h2><em class="pill" tabindex="0" {whole}>별도</em></div>'
                f'<strong class="big">{_small_units(spoken_time(load + summary_load))}</strong>{self._bar(loads)}</section>'
            )
        return (
            f'<section class="card {"c7" if once else "c12"}"><div class="ch"><h2>단계별 시간</h2></div>'
            f'<strong class="big">{_small_units(spoken_time(round(taken)) if taken >= 10 else spoken_time(taken))}</strong>{self._bar(shares)}</section>{once}'
        )
