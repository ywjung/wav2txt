"""업무 용어 교정 사전: 받아쓰기가 자주 틀리는 회사명·업무 용어를 정해진 표기로 바꾼다.

받아쓰기 모델은 프롬프트나 단어 목록을 받지 않아(모델 설명서의 'No unstructured prompting'),
변환이 끝난 뒤 사전으로 고친다. 사전 파일 형식 (UTF-8, 한 줄에 규칙 하나):

    # 주석
    S2B = 에스투비, 예스투비, 유스투비
    1인수의 = 일인 수의, 일인 수위, 일인수이

- '=' 왼쪽이 바른 표기, 오른쪽이 쉼표로 나눈 틀린 표기들이다.
- 틀린 표기 안의 띄어쓰기는 '있어도 없어도 된다'로 본다 ('일인 수위'는 '일인수위'도 고친다).
- 틀린 표기는 단어 앞부분에서만 찾는다. 뒤에 붙은 조사는 그대로 둔다 ('에스투비에서는' → 'S2B에서는').
  단어 가운데에서 시작하는 것('하에스투비')은 고치지 않는다. 영문·숫자는 대소문자를 가리지 않는다.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from wav2txt.models import Utterance, Word

TERMS_ENV = "WAV2TXT_TERMS"

# 틀린 표기가 단어 가운데에서 시작하거나, 영문·숫자 단어 중간에서 끝나지 않게 한다
_WORD_CHAR = r"[0-9A-Za-z가-힣]"
_LEFT = rf"(?<!{_WORD_CHAR})"
_RIGHT = r"(?![0-9A-Za-z])"


class TermsError(ValueError):
    pass


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def _variant_pattern(variant: str) -> str:
    return r"\s*".join(re.escape(part) for part in variant.split())


class Terms:
    """틀린 표기 → 바른 표기 사전."""

    def __init__(self, rules: dict[str, str], source: str = "") -> None:
        self.rules = dict(rules)  # 틀린 표기(띄어쓰기 없앤 소문자) → 바른 표기
        self.source = source
        self._display: dict[str, str] = {}
        self._pattern: re.Pattern[str] | None = None

    @classmethod
    def parse(cls, text: str, source: str = "") -> Terms:
        rules: dict[str, str] = {}
        variants: list[str] = []
        where = f"{source}:" if source else "줄 "
        for number, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            canonical, sep, rest = line.partition("=")
            canonical = canonical.strip()
            wrong = [v.strip() for v in rest.split(",") if v.strip()]
            if not sep or not canonical or not wrong:
                raise TermsError(f"{where}{number}: '바른 표기 = 틀린 표기1, 틀린 표기2' 형식이 아닙니다: {raw.strip()}")
            for variant in wrong:
                key = _key(variant)
                if re.sub(r"\s+", "", variant) == re.sub(r"\s+", "", canonical):
                    continue  # 바른 표기 자체는 바꿀 필요가 없다 (대소문자만 다르면 고친다)
                if key in rules and rules[key] != canonical:
                    raise TermsError(
                        f"{where}{number}: '{variant}'가 '{rules[key]}'와 '{canonical}' 두 곳에 들어 있습니다"
                    )
                if key not in rules:
                    variants.append(variant)
                rules[key] = canonical
        terms = cls(rules, source)
        if variants:
            # 긴 표기부터 찾는다 ('에스투비'가 '에스투'보다 먼저)
            ordered = sorted(variants, key=lambda v: len(_key(v)), reverse=True)
            body = "|".join(_variant_pattern(v) for v in ordered)
            terms._pattern = re.compile(f"{_LEFT}(?:{body}){_RIGHT}", re.IGNORECASE)
        return terms

    @classmethod
    def load(cls, path: Path) -> Terms:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise TermsError(f"용어 사전 파일이 없습니다: {path}") from None
        except UnicodeDecodeError:
            raise TermsError(f"용어 사전 파일은 UTF-8이어야 합니다: {path}") from None
        return cls.parse(text, source=str(path))

    def __len__(self) -> int:
        return len(self.rules)

    def apply_text(self, text: str) -> str:
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self.rules[_key(m.group(0))], text)

    def apply_words(self, words: Sequence[Word]) -> list[Word]:
        """단어 목록을 고친다. 틀린 표기가 여러 단어에 걸치면 한 단어로 합친다(시간은 첫 단어 시작 ~ 끝 단어 끝)."""
        if self._pattern is None or not words:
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

        out: list[Word] = []
        i = 0
        for m in self._pattern.finditer(joined):
            first, last = word_at(m.start()), word_at(m.end() - 1)
            if first < i:
                continue
            out.extend(words[i:first])
            text = (
                joined[starts[first] : m.start()]
                + self.rules[_key(m.group(0))]
                + joined[m.end() : starts[last] + len(texts[last])]
            )
            out.append(Word(text, words[first].start, words[last].end))
            i = last + 1
        out.extend(words[i:])
        # 한 단어 안에서 두 번 고칠 곳이 있으면(드묾) 위에서 첫 곳만 고쳤으므로 단어마다 한 번 더 적용한다
        return [w if self.apply_text(w.text) == w.text else replace(w, text=self.apply_text(w.text)) for w in out]

    def apply(self, utterances: Sequence[Utterance]) -> list[Utterance]:
        """발화마다 단어와 글자를 함께 고친다 (화면의 단어 강조와 TXT가 같은 표기가 되게)."""
        if self._pattern is None:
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


def resolve_terms(cli_value: str | None) -> Path | None:
    """사용할 용어 사전 경로: --terms > $WAV2TXT_TERMS > 없음."""
    value = cli_value or os.environ.get(TERMS_ENV)
    return Path(value).expanduser() if value else None


def load_terms(cli_value: str | None) -> Terms | None:
    path = resolve_terms(cli_value)
    return Terms.load(path) if path is not None else None
