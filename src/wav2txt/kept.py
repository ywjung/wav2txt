"""끝난 변환 결과를 이 컴퓨터의 폴더에 남긴다. 서버를 껐다 켜도 화면의 '최근 결과'에서 다시 열 수 있다.

- 남기는 것: 받아쓴 대본, 화자, 고친 줄, 정한 이름, 요약. 소리는 남기지 않는다.
- 통화 내용이 디스크에 남으므로 이 사용자만 읽을 수 있게 만들고, 마지막으로 바뀐 지 KEEP_DAYS일이 지나면 지운다.
- 작업 하나가 파일 하나다. 첫 줄은 목록에 보일 것(대본 없이), 둘째 줄은 나머지라 목록은 첫 줄만 읽는다.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result

VERSION = 1
KEEP_DAYS = 30
RESULTS_ENV = "WAV2TXT_RESULTS"
RESULTS_FOLDER = "results"
NO_RESULTS = "none"
_JOB_ID = re.compile(r"[0-9a-f]{12}")


def resolve_results_dir(cli_value: str | None, model_dir: Path) -> tuple[Path | None, bool]:
    """결과를 남길 폴더와, 사용자가 직접 지정했는지: --results > $WAV2TXT_RESULTS > 모델 폴더 옆 results. none이면 남기지 않는다."""
    value = cli_value or os.environ.get(RESULTS_ENV)
    if value and value.strip().lower() == NO_RESULTS:
        return None, True
    if value:
        return Path(value).expanduser(), True
    return model_dir.parent / RESULTS_FOLDER, False


class ResultStore:
    def __init__(self, folder: Path, days: int = KEEP_DAYS) -> None:
        self.folder = folder
        self.days = days

    def prepare(self) -> None:
        """폴더를 만든다. 만들거나 쓸 수 없으면 OSError."""
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not os.access(self.folder, os.W_OK | os.X_OK):
            raise PermissionError(13, "폴더에 쓸 수 없습니다", str(self.folder))

    def save(self, job_id: str, item: Mapping[str, Any], record: Mapping[str, Any]) -> None:
        """작업 하나를 쓴다. 쓰다 끊겨도 전에 남긴 것이 깨지지 않게 다 쓴 뒤에 바꿔 놓는다."""
        path = self._path(job_id)
        if path is None:
            raise ValueError(f"작업 번호가 아닙니다: {job_id!r}")
        self.prepare()
        draft = path.with_name(path.name + ".tmp")
        with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            f.write(json.dumps({"version": VERSION, "item": item}, ensure_ascii=False) + "\n")
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(draft, path)

    def item(self, job_id: str) -> dict[str, Any] | None:
        """목록에 보일 것만. 없거나 읽을 수 없으면 None."""
        return self._read(job_id, whole=False)

    def load(self, job_id: str) -> dict[str, Any] | None:
        """save()에 넘긴 record. 없거나 읽을 수 없으면 None."""
        return self._read(job_id, whole=True)

    def delete(self, job_id: str) -> bool:
        """남긴 결과를 지운다. 지울 것이 있었는지 돌려준다."""
        path = self._path(job_id)
        try:
            if path is not None:
                path.unlink()
                return True
        except (FileNotFoundError, NotADirectoryError):
            pass
        return False

    def drop_old(self) -> None:
        """마지막으로 바뀐 지 days일이 지난 결과를 지운다. 여기서 만들지 않은 파일은 건드리지 않는다."""
        limit = time.time() - self.days * 86400
        for path in self.folder.glob("*.json*") if self.folder.is_dir() else ():
            name, _, rest = path.name.partition(".")
            if _JOB_ID.fullmatch(name) and rest in ("json", "json.tmp"):
                try:
                    if path.stat().st_mtime < limit:
                        path.unlink()
                except FileNotFoundError:  # 그사이 지우거나 다 쓴 파일
                    pass

    def _path(self, job_id: str) -> Path | None:
        return self.folder / f"{job_id}.json" if _JOB_ID.fullmatch(job_id) else None  # 주소로 온 글자가 다른 파일을 가리키지 않게

    def _read(self, job_id: str, whole: bool) -> dict[str, Any] | None:
        path = self._path(job_id)
        try:
            if path is None:
                return None
            with open(path, encoding="utf-8") as f:
                head = json.loads(f.readline())
                if head["version"] != VERSION:
                    return None
                found = json.loads(f.readline()) if whole else head["item"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return found if isinstance(found, dict) else None


# ---------- 결과 ↔ JSON ----------
# 단어가 거의 전부라(3시간이면 수만 개) 이름표 없이 차례로 적는다


def _word(w: Word) -> list[Any]:
    return [w.text, float(w.start), float(w.end), w.confidence]


def result_to_record(result: Result) -> dict[str, Any]:
    return {
        "utterances": [[u.speaker, float(u.start), float(u.end), u.text, [_word(w) for w in u.words], list(u.overlap)] for u in result.utterances],
        "words": [_word(w) for w in result.words],
        "turns": [[float(t.start), float(t.end), t.speaker] for t in result.turns],
        "duration": result.duration,
        "timings": result.timings,
        "warnings": result.warnings,
    }


def result_from_record(record: Mapping[str, Any]) -> Result:
    return Result(
        [Utterance(who, start, end, text, tuple(Word(*w) for w in words), tuple(overlap))
         for who, start, end, text, words, overlap in record["utterances"]],
        [Word(*w) for w in record["words"]],
        [Turn(*t) for t in record["turns"]],
        record["duration"],
        dict(record["timings"]),
        list(record["warnings"]),
    )
