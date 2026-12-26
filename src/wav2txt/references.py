"""화면에서 듣고 고친 대본을 정답 원고로 저장한다. scripts/evaluate.py가 읽는 폴더 모양이다.

녹음이 디스크에 남으므로 wav2txt-ui를 --references로 켰을 때만 쓴다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import count
from pathlib import Path
from typing import Any

KIND = "corrected"  # meta.json의 kind. 정답의 시간이 모델이 구한 단어 시간이라 evaluate.py가 DER을 재지 않는다
DEFAULT_DIR = Path("samples/calls")
MAX_NAME = 60


class ReferenceExists(RuntimeError):
    """이 녹음의 정답 원고가 이미 있다. 공들여 고친 것일 수 있어 묻지 않고 덮어쓰지 않는다."""


def save_reference(
    folder: Path, job_id: str, filename: str, language: str | None, wav: bytes, result: Mapping[str, Any], names: Mapping[str, str],
    replace: bool = False,
) -> Path:
    """result(화면이 그리는 결과 JSON)와 녹음을 folder 아래에 저장하고 그 폴더를 돌려준다. names는 사용자가 정한 화자 이름."""
    target = _target(folder, filename, wav, job_id, replace)
    shown = {s: names.get(s) or result["roles"].get(s) or s for s in result["speakers"]}
    first: dict[str, str] = {}
    for s, name in shown.items():  # 같은 이름을 받은 화자는 한 사람이다
        first.setdefault(name, re.sub(r"\s", "_", s))
    label = {s: first[name] for s, name in shown.items()}
    lines = [(label[u["speaker"]], u["text"]) for u in result["utterances"] if u["text"]]
    turns = [(label[x["speaker"]], x["start"], x["end"] - x["start"]) for x in result["spans"] if x["end"] > x["start"]]

    target.mkdir(parents=True, exist_ok=True)
    (target / "audio.wav").write_bytes(wav)
    (target / "reference.txt").write_text("".join(f"{who}: {text}\n" for who, text in lines), encoding="utf-8")
    (target / "reference.rttm").write_text(
        "".join(f"SPEAKER {target.name} 1 {start:.3f} {length:.3f} <NA> <NA> {who} <NA> <NA>\n" for who, start, length in turns),
        encoding="utf-8",
    )
    meta = {
        "name": target.name, "description": "화면에서 고친 정답 원고", "kind": KIND, "language": language,
        "num_speakers": len({who for who, _ in lines}), "duration": result["duration"], "fixed_lines": len(result["edits"]), "job": job_id,
    }
    (target / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 이것이 있어야 세트로 읽힌다
    return target


def _target(folder: Path, filename: str, wav: bytes, job_id: str, replace: bool) -> Path:
    base = re.sub(r'[\\:*?"<>|\s\x00-\x1f]', "_", Path(filename).stem).strip("._")[:MAX_NAME] or "녹음"
    for n in count(1):
        target = folder / (base if n == 1 else f"{base}-{n}")
        audio = target / "audio.wav"
        if not audio.is_file():
            return target
        if audio.stat().st_size == len(wav) and audio.read_bytes() == wav:
            try:
                saved_by = json.loads((target / "meta.json").read_text(encoding="utf-8")).get("job")
            except (OSError, ValueError):
                saved_by = job_id  # 저장하다 만 폴더
            if saved_by != job_id and not replace:
                raise ReferenceExists(f"이 녹음의 정답 원고가 이미 있습니다: {target}")
            return target
    raise AssertionError  # count()는 끝나지 않는다
