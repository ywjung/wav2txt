#!/usr/bin/env python3
"""저장소에 올리면 안 되는 것(개인정보, 토큰, 실제 통화의 말)이 들어 있는지 본다. 이 저장소는 GitHub에 공개되어 있다.

    python3 scripts/check_private.py          # 지금 작업 폴더의 파일 (커밋하기 전에)
    git config core.hooksPath .githooks       # 이 컴퓨터에서 push할 때마다 저절로 검사 (한 번만)

- 전화·주민등록·사업자등록·카드 번호, 이메일, 홈 폴더 경로, 토큰
- samples/ 의 통화 대본과 이어진 10글자가 같은 말 (띄어쓰기와 문장부호는 빼고 견준다). 공개 시험 녹음과 흔한 인사말은 괜찮다
- push할 때는 올라갈 파일 전체와, 아직 올리지 않은 커밋마다의 파일과 메시지도 본다. 나중 커밋에서 지웠어도 기록에는 남기 때문이다

찾은 내용은 적지 않고 자리와 종류만 알린다. 그림 속 글자는 읽지 못한다. 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

PIECE = 10  # 통화 대본과 이만큼(글자) 이어서 같으면 옮겨 적은 것으로 본다
PUBLIC = ("testsets", "fleurs", "ko_aba.txt")  # samples/ 아래 공개 시험 녹음. 정답 원고를 인용해도 된다
STOCK = (  # 어느 고객센터에서나 하는 말과, 예시 사전(examples/)에 틀린 표기로 적어 둔 말
    "안녕하세요 무엇을 도와드릴까요", "입니다 무엇을 도와드릴까요 네", "감사합니다 고맙습니다", "네 감사합니다 안녕히 계세요",
    "안녕하십니까 스튜디오",
)
SHOWN = 20  # 한 번에 보여 줄 자리의 수

NUMBER = r"(?<![\w.-]){}(?![\w-])"
PATTERNS = {
    "전화번호": NUMBER.format(r"(?:01[016789][-. ]?\d{3,4}[-. ]?\d{4}|0(?:2|[3-6]\d|70|80)[-. )]{1,2}\d{3,4}[-. ]\d{4})"),
    "주민등록번호": NUMBER.format(r"\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[- ]?[1-8]\d{6}"),
    "사업자등록번호": NUMBER.format(r"\d{3}-\d\d-\d{5}"),
    "카드 번호": NUMBER.format(r"\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}"),
    "이메일": r"[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}",
    "홈 폴더 경로": r"(?:/Users/|/home/|\b[A-Za-z]:\\+Users\\+)[\w.-]+",
    "토큰": r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{20,}|sk-[\w-]{20,}|AKIA[0-9A-Z]{16}|xox[abprs]-[\w-]{10,})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----",
}
FINE = re.compile(  # 예시로 쓰는 값
    r"010\D?1234\D?567[89]|.*@(?:[\w-]+\.)*example\.(?:com|org|net)|noreply@anthropic\.com|.*@users\.noreply\.github\.com|git@github\.com"
    r"|.*[/\\](?:Shared|runner|user|me)"
)
LABEL = re.compile(r"^\s*(?:\[[^\]\n]*\]\s*)?(?:[^:\n]{1,20}:\s)?")  # 대본 줄 앞의 시각과 화자 이름


def letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def pieces(text: str) -> Iterator[str]:
    for line in text.splitlines():
        said = letters(LABEL.sub("", line))
        yield from (said[i : i + PIECE] for i in range(len(said) - PIECE + 1))


def call_pieces(samples: Path) -> set[str]:
    """통화 대본에 나오는 10글자 조각들. 공개 시험 녹음과 흔한 인사말에도 나오는 것은 뺀다."""
    private, public = set(), set(pieces("\n".join(STOCK)))
    for path in samples.rglob("*.txt") if samples.is_dir() else ():
        inside = path.relative_to(samples).parts
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        (public if inside[0] in PUBLIC else private).update(pieces(text))
    return private - public


class Checker:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls = call_pieces(root / "samples")
        self.found: list[str] = []

    def git(self, *args: str) -> bytes:
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True).stdout

    def look(self, where: str, text: str, note: str = "") -> None:
        """text에서 찾은 것의 자리와 종류를 적는다. 내용은 적지 않는다."""
        spots: set[tuple[int, str]] = set()
        for kind, pattern in PATTERNS.items():
            for m in re.finditer(pattern, text):
                if not FINE.fullmatch(m.group(0)):
                    spots.add((text.count("\n", 0, m.start()) + 1, kind))
        if self.calls:
            plain, lines = [], []  # 글자만 남긴 글과, 글자마다 몇째 줄이었는지
            for n, line in enumerate(text.splitlines(), 1):
                kept = letters(line)
                plain.append(kept)
                lines += [n] * len(kept)
            joined = "".join(plain)
            spots |= {(lines[i], "통화 대본과 같은 말") for i in range(len(joined) - PIECE + 1) if joined[i : i + PIECE] in self.calls}
        self.found += [f"{where}:{line} {kind}{note}" if line else f"{where} {kind}{note}" for line, kind in sorted(spots)]

    def file(self, path: str, data: bytes, note: str = "") -> None:
        seen = len(self.found)
        self.look("", path, note)
        if len(self.found) > seen:  # 이름에 든 것을 그대로 보여 주지 않는다
            self.found[seen:] = [f"파일 이름 {spot.split(' ', 1)[1]}" for spot in self.found[seen:]]
            path = "(이름을 가린 파일)"
        if b"\0" not in data[:8192]:
            self.look(path, data.decode("utf-8", errors="replace"), note)

    def folder(self) -> None:
        """작업 폴더의 파일: 커밋한 것과, 아직 커밋하지 않았지만 git이 무시하지 않는 것."""
        for path in sorted(set(self._names(self.git("ls-files", "-z", "--cached", "--others", "--exclude-standard")))):
            if (self.root / path).is_file():
                self.file(path, (self.root / path).read_bytes())

    def push(self, sha: str, known: Iterable[str]) -> list[str]:
        """sha를 올리면 공개되는 것: 그 파일들과, 아직 올리지 않은 커밋들(known에서 닿지 않는 것). 새로 바뀐 그림의 이름을 돌려준다."""
        blobs = set()
        for entry in self._names(self.git("ls-tree", "-r", "-z", sha)):
            info, path = entry.split("\t", 1)
            _, kind, blob = info.split()
            if kind == "blob":
                blobs.add(blob)
                self.file(path, self.git("cat-file", "blob", blob))
        pictures = []
        for commit in self.git("rev-list", sha, "--not", *known).decode().split():
            note = f" (앞선 커밋 {commit[:7]})"
            self.look(f"커밋 메시지 {commit[:7]}", self.git("log", "-1", "--format=%B", commit).decode("utf-8", errors="replace"))
            changed = self._names(self.git("diff-tree", "-r", "-z", "-m", "--root", "--no-commit-id", commit))
            for info, path in zip(changed[::2], changed[1::2]):
                blob, status = info.split()[3:5]
                if path.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")) and status != "D":
                    pictures.append(path)
                if status != "D" and blob not in blobs and set(blob) != {"0"}:
                    blobs.add(blob)
                    self.file(path, self.git("cat-file", "blob", blob), note)
        return sorted(set(pictures))

    @staticmethod
    def _names(out: bytes) -> list[str]:
        return [name for name in out.decode("utf-8", errors="replace").split("\0") if name]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="저장소에 올리면 안 되는 개인정보와 통화 내용이 있는지 봅니다.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="저장소 폴더 (기본: 이 스크립트의 저장소)")
    p.add_argument("--pre-push", metavar="원격", help="git의 pre-push 훅이 쓴다: 표준 입력으로 받은 커밋들을 본다")
    args = p.parse_args(argv)
    say = lambda text: print(text, file=sys.stderr)  # noqa: E731

    checker = Checker(args.root.resolve())
    pictures: list[str] = []
    if args.pre_push:
        for line in sys.stdin.read().splitlines():
            _, sha, _, remote_sha = line.split()
            if set(sha) == {"0"}:  # 브랜치를 지우는 push
                continue
            known = [f"--remotes={args.pre_push}"]
            if set(remote_sha) != {"0"} and not subprocess.run(["git", "cat-file", "-e", remote_sha], cwd=args.root, capture_output=True).returncode:
                known.append(remote_sha)
            pictures += checker.push(sha, known)
    else:
        checker.folder()

    if pictures:
        say(f"[개인정보 검사] 그림 {len(pictures)}개가 바뀌었습니다. 글자를 읽지 못하니 직접 확인하세요: {', '.join(pictures)}")
    if not checker.calls:
        say("[개인정보 검사] samples/에 통화 대본이 없어, 통화 내용과는 견주지 못했습니다")
    found = list(dict.fromkeys(checker.found))
    if not found:
        return 0
    say(f"[개인정보 검사] 올리면 안 되는 것이 {len(found)}곳에 있습니다:")
    for spot in found[:SHOWN]:
        say(f"  {spot}")
    if len(found) > SHOWN:
        say(f"  … 그 밖에 {len(found) - SHOWN}곳")
    say("  지어낸 예시로 바꾸세요. 앞선 커밋에 있으면 그 커밋도 고쳐야 합니다")
    return 1


if __name__ == "__main__":
    sys.exit(main())
