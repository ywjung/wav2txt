"""오래 걸리는 일을 하는 동안 맥이 저절로 잠들지 않게 한다."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from subprocess import DEVNULL, Popen

CAFFEINATE = "/usr/bin/caffeinate"  # 맥에 처음부터 들어 있다. 다른 컴퓨터에는 없고, 서버는 저절로 잠들지 않는다


@contextmanager
def stay_awake() -> Iterator[None]:
    """이 안에 있는 동안만 깨워 둔다. 함수 앞에 @stay_awake()로도 쓴다. 화면은 꺼질 수 있고, 덮개를 닫으면 잠든다."""
    try:
        # -i는 배터리에서도 듣는다(-s는 전원을 연결했을 때만). -w: 이 프로그램이 갑자기 끝나도 깨워 둔 채로 남지 않는다
        keeper = Popen([CAFFEINATE, "-i", "-w", str(os.getpid())], stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)
    except OSError:
        keeper = None
    try:
        yield
    finally:
        if keeper is not None:
            keeper.terminate()
            keeper.wait()
