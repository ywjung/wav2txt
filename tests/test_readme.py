"""README의 명령 예시를 그대로 복사해 실행할 수 있는지 확인한다."""

import re
import shlex
from pathlib import Path

from wav2txt.cli import build_parser

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def example_commands() -> list[str]:
    blocks = re.findall(r"^( *)```bash\n(.*?)^\1```", README, re.S | re.M)
    lines = [line.strip() for _, block in blocks for line in block.splitlines() if line.strip()]
    tables = re.findall(r"^\| 할 일 \| 명령 \|\n\|[-| ]+\|\n((?:\|.*\n)+)", README, re.M)
    cells = [row.rsplit("|", 2)[1].strip() for table in tables for row in table.splitlines()]
    assert all(re.fullmatch(r"`[^`]+`", cell) for cell in cells)
    return lines + [cell.strip("`") for cell in cells]


def test_example_commands_have_no_trailing_notes():
    # zsh 기본 설정은 직접 친 명령 뒤의 '# 설명'을 인자로 넘기고, '#'로 시작하는 줄은 명령으로 읽는다
    commands = example_commands()
    assert len(commands) >= 15
    assert [c for c in commands if re.search(r"(^|\s)#", c)] == []


def test_example_wav2txt_commands_run_as_they_are_copied():
    # 설치만 하면 PATH에 없으므로 짧은 이름은 "command not found"가 된다
    programs = ("~/wav2txt/bin/wav2txt", "~/wav2txt/bin/wav2txt-ui")
    seen = 0
    for command in example_commands():
        words = shlex.split(command, comments=True)
        from_source = words[:2] == ["uv", "run"]
        program, *args = words[2:] if from_source else words
        if program.rsplit("/", 1)[-1] not in ("wav2txt", "wav2txt-ui"):
            continue
        seen += 1
        assert from_source or program in programs, command
        if not program.endswith("-ui"):
            build_parser().parse_args(args)  # 없는 옵션이면 SystemExit
    assert seen >= 9
