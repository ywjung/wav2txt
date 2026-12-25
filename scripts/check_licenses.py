"""번들에 들어갈 파이썬 패키지와 모델의 라이선스를 점검하고 THIRD_PARTY_NOTICES.md를 만든다.

    uv run python scripts/check_licenses.py --requirements wav2txt-bundle/requirements.lock.txt \
        --models models/REVISIONS.json --output THIRD_PARTY_NOTICES.md

분류
  허용    MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0, Unlicense, Zlib, CC0, HPND, BSL-1.0(Boost), CNRI-Python 등 허용형
  주의    LGPL: 사내 사용은 가능. 외부에 재배포하면 소스 제공·재링크 허용 등 의무가 생김
  금지    GPL, AGPL, SSPL, 비상업(NC), BUSL, Commons Clause
  판단불가 라이선스 정보를 찾지 못했거나, 패키지가 스스로 밝힌 라이선스를 알아보지 못함

금지나 판단불가가 있으면 종료 코드 1로 실패한다. 사람이 검토한 예외는 licenses/allowlist.toml에 근거와 함께 적는다.
외부 도구 없이 설치된 패키지 메타데이터(importlib.metadata)만 읽는다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = ROOT / "licenses" / "allowlist.toml"

ALLOWED, CAUTION, DENIED, UNKNOWN, REVIEWED = "허용", "주의", "금지", "판단불가", "검토 완료"
RANK = {ALLOWED: 0, REVIEWED: 0, CAUTION: 1, UNKNOWN: 2, DENIED: 3}

DENY_PATTERNS = [
    r"\bAGPL", r"Affero", r"\bSSPL", r"Server Side Public", r"Commons Clause", r"\bBUSL", r"Business Source",
    r"Non-?Commercial", r"CC[- ]BY[- ]NC", r"\bGPL", r"GNU General Public",
]
CAUTION_PATTERNS = [r"\bLGPL", r"Lesser General Public", r"Library General Public"]
ALLOW_PATTERNS = {
    "MIT": [r"\bMIT\b", r"Permission is hereby granted, free of charge"],
    "BSD": [r"\bBSD\b", r"\b0BSD\b", r"Redistribution and use in source and binary forms"],
    "Apache-2.0": [r"Apache"],
    "ISC": [r"\bISC\b"],
    "PSF": [r"\bPSF\b", r"Python Software Foundation"],
    "MPL-2.0": [r"\bMPL\b", r"Mozilla Public"],
    "Unlicense": [r"Unlicense"],
    "Zlib": [r"\bZlib\b"],
    "CC0": [r"\bCC0\b"],
    "HPND": [r"\bHPND\b", r"Historical Permission"],
    "BSL-1.0": [r"\bBSL-1\.0\b", r"Boost Software License"],  # Boost. 금지하는 BUSL(Business Source)과 다르다
    "CNRI-Python": [r"\bCNRI-Python\b"],
}

MODEL_LICENSES = {
    "Apache-2.0": (ALLOWED, "라이선스 사본과 고지 유지"),
    "CC-BY-4.0": (ALLOWED, "출처 표시 필요 (저작자, 라이선스, 원본 링크, 변경 여부)"),
}


@dataclass
class Entry:
    name: str
    version: str
    license: str
    category: str
    note: str = ""


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _words(phrase: str) -> str:
    """문장을 줄바꿈·여러 칸 공백에도 맞는 정규식으로 바꾼다."""
    return r"\s+".join(re.escape(w) for w in phrase.split())


# 허용형 라이선스 본문 안에서 GPL을 '언급'만 하는 표준 문단들. 이 문단만 지우고 검사하므로
# 같은 파일의 다른 곳에 있는 진짜 GPL/LGPL 언급(동봉 라이브러리 등)은 그대로 잡힌다.
PERMISSIVE_BOILERPLATE = [
    # PSF 라이선스: "Python은 대부분 GPL과 호환된다"는 설명과 표
    re.compile(_words("Historically, most, but not all, Python releases have also been GPL-compatible")
               + r".*?" + _words('"not incompatible" with the GPL.'), re.S),
    # PSF 라이선스에 포함된 CNRI 라이선스의 준거법 조항 (GPL을 이름으로만 언급)
    re.compile(_words("that incorporate non-separable material that was previously distributed under the GNU General Public License (GPL)")
               + r".*?" + _words("Paragraphs 4, 5, and 7 of this License Agreement."), re.S),
    # Apache-2.0 WITH LLVM-exception: GPLv2와 함께 쓸 수 있게 해 주는 추가 허용 조항
    re.compile(_words("In addition, if you combine or link compiled forms of this Software with software that is licensed under the GPLv2")
               + r".*?" + _words("only with respect to the Combined Software."), re.S),
    # MPL-2.0 본문의 "Secondary License" 정의 (GPL 계열 이름을 나열할 뿐)
    re.compile(_words('"Secondary License" means either the GNU General Public License')
               + r".*?" + _words("any later versions of those licenses."), re.S),
]


def strip_boilerplate(text: str) -> str:
    for pattern in PERMISSIVE_BOILERPLATE:
        text = pattern.sub(" ", text)
    return text


# 이름 여러 개를 AND·OR·WITH로 이은 SPDX 식 (길어도 라이선스 본문이 아니라 식으로 읽는다)
SPDX_EXPRESSION = re.compile(r"\(*[\w.+-]+\)*(?:\s+(?:AND|OR|WITH)\s+\(*[\w.+-]+\)*)+")


def _unwrap(text: str) -> str:
    """식 전체를 감싼 괄호를 벗긴다. '(A) OR (B)'처럼 앞뒤 괄호가 짝이 아니면 그대로 둔다."""
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for i, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i < len(text) - 1:
                return text
        text = text[1:-1].strip()
    return text


def _split_top(text: str, operator: str) -> list[str]:
    """괄호 밖에 있는 operator에서만 나눈다. 'GPL AND (MIT OR BSD)'를 OR에서 나누면 GPL이 선택 사항처럼 보인다."""
    parts, depth, start = [], 0, 0
    for m in re.finditer(rf"[()]|\s{operator}\s", text):
        if m[0] == "(":
            depth += 1
        elif m[0] == ")":
            depth -= 1
        elif depth == 0:
            parts.append(text[start : m.start()])
            start = m.end()
    return [*parts, text[start:]]


def classify_text(text: str) -> tuple[str, str]:
    """라이선스 문자열 하나를 (분류, 짧은 이름)으로. SPDX의 OR는 가장 좋은 쪽, AND는 가장 나쁜 쪽. AND가 OR보다 먼저 묶인다."""
    text = strip_boilerplate(text).strip()
    if not text:
        return UNKNOWN, ""
    if len(text) < 200 or SPDX_EXPRESSION.fullmatch(text):
        text = _unwrap(text)
        for operator, pick in (("OR", min), ("AND", max)):
            parts = _split_top(text, operator)
            if len(parts) > 1:
                return pick((classify_text(p) for p in parts), key=lambda p: RANK[p[0]])
    for pattern in CAUTION_PATTERNS:  # LGPL은 GPL 패턴보다 먼저 확인
        if re.search(pattern, text, re.I):
            return CAUTION, "LGPL"
    for pattern in DENY_PATTERNS:
        if re.search(pattern, text, re.I):
            return DENIED, re.search(pattern, text, re.I).group(0)
    for short, patterns in ALLOW_PATTERNS.items():
        if any(re.search(p, text, re.I if short != "MIT" else 0) for p in patterns):
            return ALLOWED, short
    return UNKNOWN, text[:60]


def declared_licenses(dist: metadata.Distribution) -> list[str]:
    """패키지가 메타데이터에 스스로 밝힌 라이선스를 우선순위대로 모은다."""
    meta = dist.metadata
    sources = []
    if meta.get("License-Expression"):
        sources.append(meta["License-Expression"])
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    classifiers = [c for c in classifiers if c != "OSI Approved"]
    if classifiers:
        sources.append(" AND ".join(classifiers) if len(classifiers) == 1 else " OR ".join(classifiers))
    if meta.get("License") and meta["License"].strip().upper() not in ("UNKNOWN", "NONE", ""):
        sources.append(meta["License"])
    return sources


def bundled_licenses(dist: metadata.Distribution) -> list[str]:
    """동봉된 LICENSE/COPYING 파일의 본문."""
    sources = []
    for file in dist.files or []:
        if re.search(r"(LICEN[CS]E|COPYING)", file.name, re.I):
            try:
                sources.append(Path(dist.locate_file(file)).read_text(encoding="utf-8", errors="ignore"))
            except (OSError, ValueError):
                pass
    return sources


def check_package(name: str, allowlist: dict) -> Entry:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return Entry(name, "?", "", UNKNOWN, "현재 환경에 설치되어 있지 않음")

    version = dist.version
    reviewed = allowlist.get(normalize(name))
    if reviewed and reviewed.get("reviewed_version") not in (None, version):
        # 버전이 바뀌면 동봉 구성이 달라질 수 있으므로 검토를 다시 받아야 한다
        return Entry(
            name, version, reviewed.get("license", ""), UNKNOWN,
            f"allowlist는 {reviewed['reviewed_version']} 기준으로 검토됨 — 새 버전 다시 검토 필요",
        )
    if reviewed:
        return Entry(name, version, reviewed.get("license", ""), REVIEWED, " ".join(reviewed.get("reason", "").split()))

    declared = [classify_text(s) for s in declared_licenses(dist)]
    if declared and declared[0][0] == UNKNOWN:
        # 동봉 파일에 다른 라이브러리의 MIT 고지가 있어도 이 패키지의 라이선스는 아니다
        return Entry(name, version, declared[0][1], UNKNOWN, "스스로 밝힌 라이선스를 알아보지 못함 — 사람이 확인 필요")
    results = declared + [classify_text(s) for s in bundled_licenses(dist)]
    known = [r for r in results if r[0] != UNKNOWN]
    if not known:
        return Entry(name, version, "", UNKNOWN, "메타데이터와 LICENSE 파일에서 라이선스를 찾지 못함")
    category, short = known[0]  # 표시할 이름은 가장 명시적인 출처(앞쪽)를 따른다
    worst = max(known, key=lambda r: RANK[r[0]])
    note = ""
    if RANK[worst[0]] > RANK[category]:
        # 보수적으로 판단: 동봉된 라이선스 파일 등에서 더 엄격한 라이선스가 보이면 그쪽으로 분류한다
        # (예: 메타데이터는 BSD지만 LGPL 네이티브 라이브러리를 동봉한 wheel). 오탐이면 allowlist에 근거와 함께 기록.
        note = f"메타데이터는 {short}이지만 동봉 파일에서 '{worst[1]}' 발견 — 사람이 확인 필요"
        category = worst[0]
    if category == CAUTION and not note:
        note = note or "사내 사용 가능. 외부 재배포 시 LGPL 의무(소스 제공·재링크 허용) 확인"
    return Entry(name, version, short, category, note)


def read_requirements(path: Path) -> list[str]:
    """설치 대상 패키지 이름 목록. 환경 표식(sys_platform 등)이 지금 플랫폼에 맞지 않는 줄은 뺀다.

    uv export는 모든 플랫폼용 패키지(Linux CUDA, Windows 전용 등)를 함께 적으므로,
    번들을 만드는 컴퓨터(= 대상과 같은 종류)에 실제로 설치되는 것만 점검한다.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            names.append(line)  # 로컬 경로 등. 조용히 빼지 않고, 설치된 패키지로 찾지 못해 '판단불가'로 멈추게 한다
            continue
        if req.marker is None or req.marker.evaluate():
            names.append(req.name)
    return names


def render(entries: list[Entry], models: dict, failed: list[Entry]) -> str:
    out = [
        "# Third-party notices / 제3자 라이선스 고지",
        "",
        f"생성일: {date.today().isoformat()} · 생성 도구: scripts/check_licenses.py",
        "",
        "> 이 문서는 각 패키지가 스스로 밝힌 라이선스 정보로 자동 생성되었습니다. 법률 자문이 아니므로",
        "> 사내 사용 전 법무 또는 오픈소스 담당자의 검토를 권장합니다.",
        "",
        "## 모델",
        "",
        "| 모델 | 커밋 | 라이선스 | 분류 | 의무 |",
        "|------|------|----------|------|------|",
    ]
    for info in models.values():
        category, duty = MODEL_LICENSES.get(info["license"], (UNKNOWN, "라이선스 확인 필요"))
        out.append(
            f"| [{info['repo_id']}](https://huggingface.co/{info['repo_id']}) | `{info['revision'][:7]}` "
            f"| {info['license']} | {category} | {duty} |"
        )
    out += [
        "",
        "모델 출처 표시 원문은 `NOTICE.md`, 모델 카드 사본은 `MODEL_CARD_*.md`에 있습니다.",
        "",
        "## 파이썬 패키지",
        "",
        "| 패키지 | 버전 | 라이선스 | 분류 | 비고 |",
        "|--------|------|----------|------|------|",
    ]
    for e in sorted(entries, key=lambda e: (-RANK[e.category], e.name.lower())):
        out.append(f"| {e.name} | {e.version} | {e.license or '-'} | {e.category} | {e.note} |")
    counts = {c: sum(1 for e in entries if e.category == c) for c in (ALLOWED, REVIEWED, CAUTION, UNKNOWN, DENIED)}
    out += ["", "## 요약", ""]
    out += [f"- {c}: {n}개" for c, n in counts.items()]
    out.append(f"- 결과: {'실패 — 금지·판단불가 항목 있음' if failed else '통과'}")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="라이선스 점검과 THIRD_PARTY_NOTICES.md 생성")
    parser.add_argument("--requirements", type=Path, required=True, help="uv export로 만든 고정 버전 목록")
    parser.add_argument("--models", type=Path, required=True, help="models/REVISIONS.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST)
    args = parser.parse_args()

    allowlist = {}
    if args.allowlist.is_file():
        raw = tomllib.loads(args.allowlist.read_text(encoding="utf-8")).get("packages", {})
        allowlist = {normalize(k): v for k, v in raw.items()}
        for name, item in allowlist.items():
            if not item.get("reason"):
                print(f"[licenses] allowlist의 {name}에 reason(검토 근거)이 없습니다", file=sys.stderr)
                return 1

    entries = [check_package(n, allowlist) for n in read_requirements(args.requirements)]
    models = json.loads(args.models.read_text(encoding="utf-8"))
    failed = [e for e in entries if e.category in (DENIED, UNKNOWN)]
    failed += [
        Entry(i["repo_id"], i["revision"][:7], i["license"], UNKNOWN, "모델 라이선스 확인 필요")
        for i in models.values()
        if i["license"] not in MODEL_LICENSES
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(entries, models, failed), encoding="utf-8")

    cautions = [e for e in entries if e.category == CAUTION]
    print(f"[licenses] 패키지 {len(entries)}개 · 모델 {len(models)}개 점검 → {args.output}")
    for e in cautions:
        print(f"[licenses] 주의  {e.name} {e.version} ({e.license}): {e.note}")
    for e in failed:
        print(f"[licenses] 실패  {e.name} {e.version}: {e.category} {e.license} {e.note}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
