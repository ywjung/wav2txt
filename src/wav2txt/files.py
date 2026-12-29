"""글 파일을 온전하게 저장한다."""

from __future__ import annotations

import os
import threading
from pathlib import Path


def write_whole(path: Path, text: str) -> None:
    """임시 파일에 다 쓴 뒤 바꿔 끼운다. 쓰다가 멈추거나 디스크가 차도 전에 있던 파일이 남고, 쓰다 만 파일이 생기지 않는다."""
    target = path.resolve()  # 링크로 연결한 파일이면 링크를 남기고 실제 파일을 바꾼다
    # 원래 이름을 붙이면 긴 이름에서 파일 이름의 길이 제한을 넘는다
    draft = target.with_name(f".wav2txt-{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        draft.write_text(text, encoding="utf-8")
        if target.exists():
            os.chmod(draft, target.stat().st_mode & 0o777)
        os.replace(draft, target)
    except BaseException:
        draft.unlink(missing_ok=True)
        raise
