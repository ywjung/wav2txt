"""업무 용어 교정 사전: 받아쓰기가 자주 틀리는 회사명·업무 용어를 정해진 표기로 바꾼다.

받아쓰기 모델은 프롬프트나 단어 목록을 받지 않아(모델 설명서의 'No unstructured prompting'),
변환이 끝난 뒤 사전으로 고친다. 사전 파일 형식 (UTF-8, 한 줄에 규칙 하나):

    # 주석
    S2B = 에스투비, 예스투비, 유스투비
    1인수의 = 일인 수의, 일인 수위, 일인수이

- '=' 왼쪽이 바른 표기, 오른쪽이 쉼표로 나눈 틀린 표기들이다.
- 틀린 표기 안의 띄어쓰기는 '있어도 없어도 된다'로 본다 ('일인 수위'는 '일인수위'도 고친다). 그 자리에 쉼표가 있어도 된다.
- 틀린 표기는 단어 앞부분에서만 찾는다. 뒤에 붙은 조사는 그대로 둔다 ('에스투비에서는' → 'S2B에서는').
  단어 가운데에서 시작하는 것('하에스투비')은 고치지 않는다. 영문·숫자는 대소문자를 가리지 않는다.
- 틀린 표기에 다른 줄의 바른 표기를 적어도 된다. 'S2B = 예스투비'가 있으면 'S2B 학교장터 = S2B 학교 장터'는
  '예스투비 학교 장터'도 고친다 (화면에서 이미 고쳐진 말을 골라 사전에 넣은 경우).

- '# ── 법령 ──'처럼 줄표나 등호 두 개 이상으로 시작하는 주석은 묶음 제목이다. 웹 화면에서 묶음별로 골라 볼 수 있다.

사전 파일은 --terms > $WAV2TXT_TERMS > 모델 폴더 옆의 terms.txt 순서로 정한다(resolve_terms).
웹 화면의 사전 관리는 같은 파일을 읽고 쓴다(TermsStore).
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

from wav2txt.models import Utterance, Word

TERMS_ENV = "WAV2TXT_TERMS"
TERMS_FILE = "terms.txt"  # 따로 지정하지 않았을 때 모델 폴더 옆에서 찾는 파일
NO_TERMS = "none"  # --terms none: 기본 사전도 쓰지 않는다

# 틀린 표기가 단어 가운데에서 시작하거나, 영문·숫자 단어 중간에서 끝나지 않게 한다
_WORD_CHAR = r"[0-9A-Za-z가-힣]"
_LEFT = rf"(?<!{_WORD_CHAR})"
_RIGHT = r"(?![0-9A-Za-z])"
# 단어가 시작할 수 있는 자리. '가-힣'이 든 식은 만드는 데만 0.08ms가 걸려, 표기마다 _LEFT를 붙인 식을 만들면
# 2만 줄 사전을 읽는 데 9초가 걸린다. 그래서 자리는 이 식 하나로 찾고 표기의 식은 그 자리에 대 본다 (_search)
_EDGE = re.compile(_LEFT)


ADDED_SECTION = "직접 추가한 용어"  # 묶음으로 나눈 사전에 화면에서 새로 넣은 용어가 들어가는 묶음


class TermsError(ValueError):
    pass


Entry = tuple[str, list[str]]  # (바른 표기, 틀린 표기들)


def _key(text: str) -> str:
    return re.sub(r"[\s,]+", "", text).casefold()


def _variant_pattern(variant: str) -> str:
    # 대소문자는 표기 안에서만 가리지 않는다((?i:...)). 식 전체에 걸면(re.IGNORECASE) 경계에 쓰는 '가-힣' 1만여 자의
    # 대소문자까지 따지느라 식 하나를 만드는 데 0.6ms가 걸려, 표기가 수천 개인 사전은 읽는 데만 수 초가 걸린다.
    # (플래그를 걸었을 때는 경계의 A-Za-z가 ı İ ſ K 네 글자도 영문자로 쳤다. 지금은 영문 52자만이다)
    return "(?i:" + r"[\s,]*".join(re.escape(part) for part in variant.split()) + ")"


def _cased(char: str) -> bool:
    """대소문자가 있는 글자인가 (한글·숫자·문장부호는 아니다)."""
    return char.lower() != char.upper()


def _search(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    """text에서 단어의 앞에 놓인 pattern을 찾는다 (식 앞에 _LEFT를 붙여 search 하는 것과 같다)."""
    for edge in _EDGE.finditer(text):
        m = pattern.match(text, edge.start())
        if m:
            return m
    return None


def _inside(variant: str, pattern: str, canonical: str, key: str) -> bool:
    """바른 표기 canonical(글자만 모으면 key) 안에 그 줄의 틀린 표기가 들어 있는가.

    'S2B 학교장터 = S2B'와 '학교장터 = 학교 장터'가 그렇다.
    """
    own = _key(variant)
    if own not in key:
        return False
    if own == key and canonical.casefold() == key and all(c.isascii() or not _cased(c) for c in canonical + variant):
        return True  # 붙여 쓴 바른 표기를 띄어 쓴 것. 가장 흔한 꼴이라 식을 만들지 않고 답한다
    return _search(re.compile(pattern), canonical) is not None


class Terms:
    """틀린 표기 → 바른 표기 사전."""

    def __init__(self, rules: dict[str, str], source: str = "") -> None:
        self.rules = dict(rules)  # 틀린 표기(띄어쓰기 없앤 소문자) → 바른 표기
        self.source = source
        self.entries: list[Entry] = []  # 파일에 적힌 순서대로. 같은 바른 표기가 여러 줄이면 하나로 모은다
        self.sections: dict[str, str] = {}  # 바른 표기 → 묶음 제목 (제목 아래에 적힌 것만. 여러 줄이면 첫 줄의 묶음)
        self._right: dict[str, str] = {}  # 안에 틀린 표기가 들어 있는 바른 표기 (이미 바른 말은 또 고치지 않는다)
        self._spoken: dict[str, str] = {}  # 틀린 표기 속의 다른 바른 표기를, 받아쓰기가 적는 틀린 표기로 풀어 쓴 것 (_spell_out)
        # 찾을 표기들의 식을 첫 글자별로 나눠 둔다. 한 식으로 묶으면 단어마다 모든 표기를 대 보아, 표기가 1만 개를
        # 넘는 사전은 1시간 분량을 고치는 데 1초 가까이 걸린다. 나누면 그 글자로 시작하는 표기만 대 본다
        self._sources: dict[str, list[tuple[int, str]]] = {}  # 표기의 첫 글자 → (찾는 순서, 식). 긴 표기가 먼저다
        self._patterns: dict[str, re.Pattern[str] | None] = {}  # 글의 글자 → 거기서 대 볼 식들을 묶은 정규식 (_pattern_at)
        self._starts: re.Pattern[str] | None = None  # 표기가 시작할 수 있는 자리: 단어의 앞이고 어느 표기의 첫 글자인 곳

    @classmethod
    def parse(cls, text: str, source: str = "") -> Terms:
        rules: dict[str, str] = {}
        variants: list[str] = []
        entries: dict[str, list[str]] = {}
        sections: dict[str, str] = {}
        section = ""
        where = f"{source}:" if source else "줄 "
        for number, raw in enumerate(text.splitlines(), 1):
            parsed = _parse_line(raw)
            if parsed is None:
                section = _section_title(raw) or section
                continue
            canonical, wrong = parsed
            if not canonical or not wrong:
                raise TermsError(f"{where}{number}: '바른 표기 = 틀린 표기1, 틀린 표기2' 형식이 아닙니다: {raw.strip()}")
            if section and canonical not in entries:
                sections[canonical] = section
            listed = entries.setdefault(canonical, [])
            listed.extend(v for v in dict.fromkeys(wrong) if v not in listed)
            for variant in wrong:
                key = _key(variant)
                if variant.split() == canonical.split():
                    continue  # 바른 표기 자체는 바꿀 필요가 없다 (대소문자나 띄어쓰기만 다르면 고친다)
                if key in rules and rules[key] != canonical:
                    raise TermsError(
                        f"{where}{number}: '{variant}'가 '{rules[key]}'와 '{canonical}' 두 곳에 들어 있습니다"
                    )
                variants.append(variant)  # 띄어쓰기만 다른 표기도 모두 찾는다 ('일인수위'는 '일인 수위'를 찾지 못한다)
                rules[key] = canonical
        terms = cls({key: _final(rules, key) for key in rules}, source)
        terms.entries, terms.sections = list(entries.items()), sections
        if variants:
            found = {v: _variant_pattern(v) + _RIGHT for v in variants}
            for canonical, wrong in terms.entries:
                # 'S2B 학교장터 = S2B': 바른 표기도 함께 찾아, 그 안의 'S2B'를 고쳐 '학교장터'가 겹치지 않게 한다
                key = _key(canonical)
                inside = any(_inside(v, found[v], canonical, key) for v in wrong if v in found)
                if inside and rules.get(_key(canonical), canonical) == canonical:
                    terms._right[_key(canonical)] = canonical
                    found[canonical] = _variant_pattern(canonical)
            for text, target in _spell_out(found, terms.entries).items():
                if _key(text) not in terms.rules and _key(text) not in terms._right:
                    terms._spoken.setdefault(_key(text), terms._replacement(_key(target)))
                    found[text] = _variant_pattern(text) + (_RIGHT if _key(target) in terms.rules else "")
            # 긴 표기부터 찾는다 ('에스투비'가 '에스투'보다 먼저)
            seen: set[str] = set()
            for text in sorted(found, key=lambda v: len(_key(v)), reverse=True):
                if found[text] not in seen:
                    seen.add(found[text])
                    terms._sources.setdefault(text.lstrip()[0], []).append((len(seen), found[text]))
            firsts = "".join(re.escape(char) for char in terms._sources)
            terms._starts = re.compile(f"{_LEFT}(?i:[{firsts}])")
        return terms

    @classmethod
    def load(cls, path: Path) -> Terms:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise TermsError(f"용어 사전 파일이 없습니다: {path}") from None
        except UnicodeDecodeError:
            raise TermsError(f"용어 사전 파일은 UTF-8이어야 합니다: {path}") from None
        except OSError as err:  # 폴더를 지정했거나 읽을 권한이 없다
            raise TermsError(f"용어 사전 파일을 읽을 수 없습니다: {path} ({err.strerror})") from None
        return cls.parse(text, source=str(path))

    def __len__(self) -> int:
        return len(self.rules)

    def _replacement(self, key: str) -> str:
        return self.rules.get(key) or self._right.get(key) or self._spoken[key]

    def _fixed(self, match: re.Match[str]) -> str:
        return self._replacement(_key(match.group(0)))

    def _pattern_at(self, char: str) -> re.Pattern[str] | None:
        """글에서 char로 시작하는 자리에 대 볼 표기들을 묶은 정규식 (없으면 None). 글자마다 처음 쓸 때 만든다."""
        if char not in self._patterns:
            ranked = list(self._sources.get(char, ()))
            if _cased(char):  # 's'로 적은 표기는 'S'로 시작하는 글에서도 찾는다. 같은 글자인지는 정규식에 묻는다
                for first, sources in self._sources.items():
                    if first != char and _cased(first) and re.fullmatch(f"(?i:{re.escape(first)})", char):
                        ranked += sources
                ranked.sort()
            self._patterns[char] = re.compile("|".join(source for _, source in ranked)) if ranked else None
        return self._patterns[char]

    def _matches(self, text: str) -> Iterator[re.Match[str]]:
        """text에서 고칠 곳을 앞에서부터 겹치지 않게 찾는다 (찾을 표기를 한 식으로 묶어 finditer로 찾는 것과 같다)."""
        done = 0
        for start in self._starts.finditer(text) if self._starts else ():
            at = start.start()
            if at < done:
                continue  # 방금 찾은 표기 안이다
            pattern = self._pattern_at(text[at])
            m = pattern.match(text, at) if pattern else None
            if m:
                done = m.end()
                yield m

    def apply_text(self, text: str) -> str:
        parts, pos = [], 0
        for m in self._matches(text):
            parts += [text[pos : m.start()], self._fixed(m)]
            pos = m.end()
        return "".join([*parts, text[pos:]]) if parts else text

    def apply_words(self, words: Sequence[Word]) -> list[Word]:
        """단어 목록을 고친다. 틀린 표기가 여러 단어에 걸치면 한 단어로 합친다(시간은 첫 단어 시작 ~ 끝 단어 끝)."""
        if self._starts is None or not words:
            return list(words)
        texts = [w.text.strip() for w in words]
        starts: list[int] = []
        joined = ""
        for t in texts:
            starts.append(len(joined))
            joined += t + " "

        def word_at(pos: int) -> int:
            # pos 글자가 들어 있는 단어 번호 (단어 사이 공백이면 앞 단어)
            lo, hi = 0, len(starts) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if starts[mid] <= pos:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        # 같은 단어에 걸친 교정은 한 묶음으로 모아 한 번에 바꾼다. 고친 글자를 다시 훑지 않아야
        # 바른 표기 안에 틀린 표기가 들어 있을 때('S2B 학교장터 = S2B') 두 번 고치지 않는다
        groups: list[tuple[int, int, list[re.Match[str]]]] = []  # (첫 단어, 끝 단어, 고칠 곳들)
        for m in self._matches(joined):
            if self._fixed(m) == m.group(0):
                continue  # 이미 바른 표기: 단어를 합치지 않고 그대로 둔다
            first, last = word_at(m.start()), word_at(m.end() - 1)
            if groups and first <= groups[-1][1]:
                first, _, matches = groups.pop()
                groups.append((first, last, [*matches, m]))
            else:
                groups.append((first, last, [m]))

        out: list[Word] = []
        i = 0
        for first, last, matches in groups:
            out.extend(words[i:first])
            text, pos = "", starts[first]
            for m in matches:
                text += joined[pos : m.start()] + self._fixed(m)
                pos = m.end()
            text += joined[pos : starts[last] + len(texts[last])]
            out.append(Word(text, words[first].start, words[last].end))
            i = last + 1
        out.extend(words[i:])
        return out

    def apply(self, utterances: Sequence[Utterance]) -> list[Utterance]:
        """발화마다 단어와 글자를 함께 고친다 (화면의 단어 강조와 TXT가 같은 표기가 되게)."""
        if self._starts is None:
            return list(utterances)
        fixed: list[Utterance] = []
        for u in utterances:
            if u.words:
                words = tuple(self.apply_words(u.words))
                text = " ".join(w.text.strip() for w in words if w.text.strip())
                fixed.append(replace(u, words=words, text=text))
            else:
                fixed.append(replace(u, text=self.apply_text(u.text)))
        return fixed


def _final(rules: dict[str, str], key: str) -> str:
    """key를 고친 표기가 다른 줄의 틀린 표기이기도 하면 그 줄까지 따라간 표기. 돌고 도는 규칙이면 적힌 그대로."""
    canonical, seen = rules[key], {key}
    while rules.get(_key(canonical), canonical) != canonical:
        if _key(canonical) in seen:
            return rules[key]
        seen.add(_key(canonical))
        canonical = rules[_key(canonical)]
    return canonical


def _spell_out(texts: Iterable[str], entries: Sequence[Entry]) -> dict[str, str]:
    """texts 속에 어떤 줄의 바른 표기가 들어 있으면, 그 자리를 그 줄의 틀린 표기로 바꾼 것 → 원래 text.

    규칙은 받아쓴 글자에 한 번만 쓴다. 'S2B 학교 장터'가 틀린 표기여도 받아쓴 글자는 '예스투비 학교 장터'라서,
    풀어 쓰지 않으면 찾지 못한다.
    """
    forms = {text: text for text in texts}
    # 줄마다 모든 글자를 훑으면 줄 수 × 표기 수만큼 걸린다(5,000줄이면 7천만 번). 글자마다 그 안에 들어 있을 수 있는
    # 바른 표기를 먼저 추려 두고(waiting), 줄 차례가 오면 추린 글자만 본다. 보는 순서는 모두 훑을 때와 같다
    by_key: dict[str, list[int]] = {}
    for i, (canonical, _) in enumerate(entries):
        by_key.setdefault(_key(canonical), []).append(i)
    lengths = sorted({len(key) for key in by_key})
    waiting: dict[int, list[str]] = {}  # 줄 번호 → 그 줄의 바른 표기가 들어 있을 수 있는 글자들 (넣은 순서)

    def enlist(text: str, after: int) -> None:
        key = _key(text)
        lines = {
            i
            for n in lengths
            if n < len(key)  # 글자가 모두 같은 줄(자기 줄의 띄어 쓴 표기)은 아래에서 어차피 건너뛴다
            for at in range(len(key) - n + 1)
            for i in by_key.get(key[at : at + n], ())
            if i > after
        }
        for i in lines:
            waiting.setdefault(i, []).append(text)

    for text in forms:
        enlist(text, -1)
    for i, (canonical, wrong) in enumerate(entries):
        candidates = waiting.pop(i, None)
        if not candidates:
            continue
        shown = re.compile(_variant_pattern(canonical) + _RIGHT)
        for text in candidates:
            m = _search(shown, text)
            if m and _key(text) != _key(canonical):
                for variant in wrong:
                    spoken = text[: m.start()] + variant + text[m.end() :]
                    if variant != text and spoken not in forms:
                        forms[spoken] = forms[text]
                        enlist(spoken, i)  # 뒤에 오는 줄의 바른 표기가 또 들어 있을 수 있다
    return {text: origin for text, origin in forms.items() if text != origin}


def _parse_line(raw: str) -> Entry | None:
    """사전 한 줄 → (바른 표기, 틀린 표기들). 빈 줄·주석이면 None. 형식이 틀리면 빈 값이 들어 있다."""
    line = raw.split("#", 1)[0].strip()
    if not line:
        return None
    canonical, _, rest = line.partition("=")
    return canonical.strip(), [v.strip() for v in rest.split(",") if v.strip()]


def _section_title(raw: str) -> str:
    """묶음 제목 주석('# ── 법령 ─────', '# == 견적 ==')이면 그 제목, 아니면 빈 글자."""
    text = raw.strip()
    comment = text.lstrip("# \t")
    if not text.startswith("#") or len(comment) < 2 or not set(comment[:2]) <= set("─=-"):
        return ""
    return comment.strip("─=- \t")


def check_entries(entries: Sequence[Entry]) -> list[Entry]:
    """화면에서 받은 항목을 다듬고 확인한다. 파일에 적을 수 없거나 위험한 값이면 TermsError."""
    merged: dict[str, list[str]] = {}
    for canonical, variants in entries:
        canonical = " ".join(canonical.split())
        cleaned = [" ".join(v.split()) for v in variants]
        cleaned = [v for v in cleaned if v]
        if not canonical and not cleaned:
            continue  # 빈 줄은 없는 것으로 본다
        if not canonical:
            raise TermsError(f"바른 표기가 비어 있습니다 (틀린 표기: {', '.join(cleaned)})")
        if not cleaned:
            raise TermsError(f"'{canonical}'의 틀린 표기가 비어 있습니다")
        for text in (canonical, *cleaned):
            if bad := next((c for c in "=#," if c in text), None):
                raise TermsError(f"'{text}'에 쓸 수 없는 글자({bad})가 있습니다")
        for variant in cleaned:
            if len(_key(variant)) < 2:
                raise TermsError(f"틀린 표기 '{variant}'는 한 글자라 엉뚱한 단어까지 고칩니다. 두 글자 이상으로 적어 주세요")
        listed = merged.setdefault(canonical, [])
        listed.extend(v for v in dict.fromkeys(cleaned) if v not in listed)
    return list(merged.items())


def rewrite(text: str, entries: Sequence[Entry]) -> str:
    """사전 파일 내용(text)의 규칙을 entries로 바꾼다. 고치지 않은 줄과 주석·빈 줄·줄 순서는 남기고, 새 항목은 끝에 붙인다.

    묶음 제목으로 나눈 파일이면 새 항목이 마지막 묶음에 섞이지 않게 '직접 추가한 용어' 묶음을 만들어 그 아래에 붙인다.
    """
    wanted = dict(entries)
    rows: list[tuple[str, Entry | None]] = []
    for raw in text.splitlines():
        parsed = _parse_line(raw)
        rows.append((raw, parsed and (" ".join(parsed[0].split()), list(dict.fromkeys(" ".join(v.split()) for v in parsed[1])))))
    # 바른 표기를 고친 항목은 새 이름이라 파일에 없다. 틀린 표기는 한 항목에만 있으므로, 그것이 적힌 줄을 그 자리에서 고친다
    written = {parsed[0] for _, parsed in rows if parsed}
    renamed = {_key(v): canonical for canonical, variants in entries if canonical not in written for v in variants}

    plan: list[tuple[str, list[str]] | None] = []  # 줄마다 (바른 표기, 남길 틀린 표기들). 규칙이 아닌 줄과 지운 항목은 None
    home: dict[str, int] = {}  # 바른 표기 → 새로 넣은 틀린 표기를 적을 줄 (남는 표기가 있는 마지막 줄, 없으면 첫 줄)
    for i, (_, parsed) in enumerate(rows):
        name = None
        if parsed:
            name = parsed[0] if parsed[0] in wanted else next((renamed[_key(v)] for v in parsed[1] if _key(v) in renamed), None)
        if name is None:
            plan.append(None)
            continue
        kept = [v for v in wanted[name] if v in parsed[1]]
        plan.append((name, kept))
        if kept or name not in home:
            home[name] = i
    placed: dict[str, set[str]] = {}  # 바른 표기 → 이미 어느 줄엔가 적힌 틀린 표기들
    for row in plan:
        if row:
            placed.setdefault(row[0], set()).update(row[1])
    for name, i in home.items():
        plan[i][1].extend(v for v in wanted[name] if v not in placed[name])

    lines: list[str] = []
    for (raw, parsed), row in zip(rows, plan):
        if parsed is None or row == parsed:
            lines.append(raw)
        elif row and row[1]:
            note = raw.partition("#")[2].strip()
            lines.append(f"{row[0]} = {', '.join(row[1])}" + (f"  # {note}" if note else ""))
    added = [f"{canonical} = {', '.join(variants)}" for canonical, variants in entries if canonical not in home]
    last = next(filter(None, map(_section_title, reversed(lines))), "")
    if added and last not in ("", ADDED_SECTION):
        lines += ["", f"# ── {ADDED_SECTION} ──"]
    lines += added
    return "\n".join(lines) + "\n" if lines else ""


NEW_FILE_HEADER = """# wav2txt 업무 용어 교정 사전
# 형식: 바른 표기 = 틀린 표기1, 틀린 표기2
"""


class TermsConflict(TermsError):
    """화면을 연 뒤 다른 곳에서 사전 파일이 바뀌었다."""


class TermsStore:
    """사전 파일 하나를 읽고 쓴다. 파일이 바뀌면 다음에 쓸 때 저절로 다시 읽는다(서버를 다시 켤 필요 없음)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.error: str | None = None  # 지금 파일을 읽지 못하는 까닭. 그동안은 마지막으로 읽은 사전을 쓴다
        self._terms: Terms | None = None
        self._version: str | None = None
        self._unreadable = False
        self._lock = threading.Lock()

    def current(self) -> Terms | None:
        with self._lock:
            self._refresh()
            return self._terms

    def state(self) -> tuple[Terms | None, str, str | None]:
        """(사전, 파일 버전, 오류)를 한 번에 돌려준다."""
        with self._lock:
            self._refresh()
            return self._terms, self._version or "", self.error

    def save(self, entries: Sequence[Entry], version: str) -> Terms:
        """항목을 파일에 쓴다. version은 화면이 읽었을 때의 버전 (그사이 파일이 바뀌었으면 TermsConflict)."""
        checked = check_entries(entries)
        with self._lock:
            self._refresh()
            if version != self._version:
                raise TermsConflict("그사이 사전 파일이 바뀌었습니다. 창을 닫았다가 다시 열어 주세요")
            if self.error:
                raise TermsError(f"사전 파일에 오류가 있어 덮어쓰지 않았습니다. 파일을 먼저 고쳐 주세요: {self.error}")
            old = self.path.read_text(encoding="utf-8-sig") if self.path.is_file() else NEW_FILE_HEADER
            text = rewrite(old, checked)
            try:
                Terms.parse(text)  # 같은 틀린 표기가 두 곳에 있는지 등은 쓰기 전에 확인한다
            except TermsError as err:
                raise TermsError(re.sub(r"^줄 \d+: ", "", str(err))) from None  # 화면에는 줄 번호가 없다
            self._write(text)
            self._version = None  # 방금 쓴 파일을 다시 읽는다
            self._refresh()
            return self._terms or Terms({}, str(self.path))

    def _refresh(self) -> None:
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            self._terms, self._version, self.error, self._unreadable = None, "", None, False
            return
        except OSError as err:
            self.error = f"사전 파일을 읽을 수 없습니다: {self.path} ({err.strerror})"
            self._unreadable = True
            return
        version = hashlib.sha256(data).hexdigest()[:16]
        if version == self._version and not self._unreadable:
            return
        self._version, self._unreadable = version, False
        try:
            self._terms, self.error = Terms.load(self.path), None
        except TermsError as err:
            self.error = str(err)

    def _write(self, text: str) -> None:
        """임시 파일에 다 쓴 뒤 바꿔 끼운다(쓰다가 멈춰도 원래 사전이 남게)."""
        target = self.path.resolve()  # 링크로 연결한 파일이면 링크를 남기고 실제 파일을 바꾼다
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(text)
                os.chmod(name, target.stat().st_mode & 0o777 if target.exists() else 0o644)
                os.replace(name, target)
            except BaseException:
                Path(name).unlink(missing_ok=True)
                raise
        except OSError as err:
            raise TermsError(f"사전 파일을 저장하지 못했습니다: {target} ({err.strerror})") from err


def resolve_terms(cli_value: str | None, model_dir: Path | None = None) -> tuple[Path | None, bool]:
    """사용할 사전 경로와, 사용자가 직접 지정했는지: --terms > $WAV2TXT_TERMS > 모델 폴더 옆 terms.txt.

    '--terms none'이면 사전을 쓰지 않는다.
    """
    value = cli_value or os.environ.get(TERMS_ENV)
    if value and value.strip().lower() == NO_TERMS:
        return None, True
    if value:
        return Path(value).expanduser(), True
    return (model_dir.parent / TERMS_FILE if model_dir is not None else None), False


def load_terms(cli_value: str | None, model_dir: Path | None = None) -> Terms | None:
    path, chosen = resolve_terms(cli_value, model_dir)
    if path is None or (not chosen and not path.is_file()):
        return None  # 기본 위치에 파일이 없으면 사전 없이 변환한다. 직접 지정한 파일이 없으면 오류
    return Terms.load(path)
