"""요약에 적힌 숫자가 대본에 나온 수인지 맞춰 본다.

받아쓴 대본에는 같은 수가 "120만"으로도 "백이십만"으로도 적히므로 한글로 적힌 수도 읽는다. 읽을 수 있는 꼴이 여럿이면 모두
나온 것으로 친다: 맞는 숫자를 틀렸다고 짚는 일이 잦으면 표시를 믿지 않게 된다. 요약에 한글로 적힌 수는 보지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from decimal import Decimal

from wav2txt.render import speaker_names, strip_labels

_DIGITS = {c: i for i, c in enumerate("영일이삼사오육칠팔구")} | {"공": 0, "륙": 6}
_SMALL = {"십": 10, "백": 100, "천": 1000}
_BIG = {"만": 10**4, "억": 10**8, "조": 10**12}
_UNITS = "십백천만억조"
_SINO = "".join(_DIGITS) + _UNITS
_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50, "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
_ONES = {"하나": 1, "둘": 2, "셋": 3, "넷": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
_BOUND = {"한": 1, "두": 2, "세": 3, "석": 3, "네": 4, "넉": 4}  # 세는 말 앞에서만 수다 ("네, 알겠습니다"는 4가 아니다)
_WORDS = {
    "첫": (1,), "하루": (1,), "이틀": (2,), "사흘": (3,), "나흘": (4,), "닷새": (5,), "엿새": (6,), "이레": (7,), "여드레": (8,), "아흐레": (9,),
    "열흘": (10,), "보름": (15,), "유월": (6,), "시월": (10,), "정오": (12,), "자정": (0, 12, 24), "반년": (6,), "한두": (1, 2), "두세": (2, 3),
    "두서너": (2, 3, 4), "서너": (3, 4), "너댓": (4, 5), "네댓": (4, 5), "대여섯": (5, 6), "예닐곱": (6, 7), "일고여덟": (7, 8), "여덟아홉": (8, 9),
}
_COUNTERS = (
    "개|명|분|번|건|시|달|주|장|권|대|살|가지|군데|곳|차례|배|마리|줄|칸|사람|학교|업체|회사|기관|통|잔|병|박스|상자|자리|켤레|쪽|벌|채|자루|"
    "편|팀|반|층|해|종류|단계|부|곡|판|그루|송이|묶음|세트|꾸러미|바퀴|끼|식구|집|달치|월|일|년|초|원|호|차|인|조|항|회|점|급|단|과|학년|학기|"
    "위|등|도|동|실|프로|퍼센트|평|미터|킬로|센티|그램|톤|리터|교시|분기|박|세|페이지|여"
)
# 한 글자 한자어 수와 세는 말이 붙은 꼴이지만 다른 뜻으로 훨씬 자주 쓰는 말
_NOT_SINO = (
    "이번|이동|이분|이장|이건|이점|이과|이명|이도|이인|이주|이월|이회|이단|이세|이부|이반|이실|이원|이대|이해|이집|이편|이곳|이쪽|이달|"
    "일반|일단|일부|일시|일과|일대|일회용|일원|일도|일해|일주문|사장|사건|사원|사회|사과|사항|사명|사단|사분|사인|사점|사도|사실|사부|사주|"
    "사동|사호|사시|사세|사업|오반|오도|오해|오인|오일장|구분|구호|구인|구장|구단|구점|구회|구원|구도|구조|구급|구실|구명|구미|공개|공동|공급|"
    "공장|공원|공인|공부|공정|공과|공조|공실|공시|공회|공통|영주|영세|영어|영업|영도|영동|조장|조원|조회|조항|조건|조인|조도|조실|조편|"
    "천장|천개|백분|백일|만점|만일|만세|만료|만원 버스|억지|십분"
)
_NUM = r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
_PIECE = re.compile(rf"(?P<num>{_NUM})(?P<unit>[{_SINO}]*)|(?<![가-힣])[{_SINO}]+")
_SAME_DIGITS = re.compile(r" ?[-,] ?| |에 ?|다시 ?")
_NATIVE = re.compile(
    rf"(?<![가-힣])(?:(?P<word>{'|'.join(sorted(_WORDS, key=len, reverse=True))})|(?P<tens>{'|'.join(_TENS)}) ?(?P<rest>{'|'.join([*_ONES, *_BOUND])})?"
    rf"|(?P<one>{'|'.join(_ONES)})|(?P<bound>{'|'.join(_BOUND)})(?= ?(?:{_COUNTERS})))"
)
_POINT = re.compile(rf"(?<![가-힣0-9])([{_SINO}]+|[0-9]+) ?[점쩜] ?([{''.join(_DIGITS)}]+|[0-9]+)")
_PHONE = r"[0-9]{2,4}(?:-[0-9]{3,4}){1,2}(?![0-9])"
_WRITTEN = re.compile(rf"(?<![A-Za-z0-9])(?:{_PHONE}|{_NUM}(?:[{_UNITS}](?: ?{_NUM}(?=[{_UNITS}])|(?<=[만억조]){_NUM})?)*)")


def _value(text: str) -> Decimal | None:
    """'120만', '백이십만', '5백만', '1억 2천만' → 수. 수로 읽을 수 없으면 None."""
    total = section = Decimal(0)
    number, small, big = None, 10**4, 10**16
    for token in re.findall(r"[0-9]+(?:\.[0-9]+)?|\S", text.replace(",", "")):
        if token in _SMALL:
            if _SMALL[token] >= small:
                return None
            small = _SMALL[token]
            section, number = section + (1 if number is None else number) * small, None
        elif token in _BIG:
            if _BIG[token] >= big:
                return None
            big, small = _BIG[token], 10**4
            total, section, number = total + (section + (number or 0) or 1) * big, Decimal(0), None
        elif number is None and (token in _DIGITS or token[0].isdecimal()):
            number = Decimal(_DIGITS.get(token, token))
        else:
            return None
    return total + section + (number or 0)


def _digits(text: str) -> str:
    """'공일공' → '010'."""
    return "".join(str(_DIGITS.get(c, c)) for c in text)


class _Heard:
    """대본에 나온 수들: 값과, 전화번호·내선처럼 하나씩 읽은 숫자."""

    def __init__(self, transcript: str) -> None:
        self.values: set[Decimal] = set()
        self.spelled: list[str] = []
        for line in strip_labels(transcript).splitlines():
            self._read_native(line)
            self._read_sino(line)

    def has(self, written: str) -> bool:
        if "-" in written:
            return self._spelled_out(written.replace("-", "")) or all(map(self.has, written.split("-")))
        if _value(written) in self.values or self._spelled_out(written):
            return True
        if written.endswith("조"):  # 3조: 세 번째 모둠
            return self.has(written[:-1])
        return "." in written and all(map(self.has, written.split(".")))  # 12.26 = 12월 26일

    def _spelled_out(self, digits: str) -> bool:
        """하나씩 읽은 숫자 그대로이거나, 전화번호처럼 긴 숫자의 한 토막(네 자리 이상)인가."""
        return any(digits == said or (len(digits) >= 4 and len(said) >= 7 and digits in said) for said in self.spelled)

    def _read_native(self, line: str) -> None:
        for m in _NATIVE.finditer(line):
            if m["word"]:
                self.values.update(map(Decimal, _WORDS[m["word"]]))
            else:
                self.values.add(Decimal(_TENS.get(m["tens"], 0) + (_ONES | _BOUND).get(m["rest"] or m["one"] or m["bound"], 0)))
        if re.search(r"시간? ?반(?![가-힣])|시간? ?반(?:에|이|쯤|까지|부터|으로|정도)", line):
            self.values.add(Decimal(30))

    def _read_sino(self, line: str) -> None:
        for whole, part in _POINT.findall(line):
            if (value := _value(whole)) is not None:
                self.values.add(Decimal(f"{value}.{_digits(part)}"))
        pieces = list(_PIECE.finditer(line))
        for i, first in enumerate(pieces):
            if self._is_number(line, first):
                self.values.update(self._readings(first))
            if re.search(r"[십백천]$", first[0]) and re.match(r".{1,8}?[십백천]만", line[first.end():]):  # '2천에서 3천만 원'
                self.values.update(self._values_of(first[0] + "만"))
            joined = first[0]
            for before, after in zip(pieces[i:i + 4], pieces[i + 1:i + 5]):  # '1억 2천만', '만 오천'처럼 띄어 쓴 한 수
                if line[before.end():after.start()] != " ":
                    break
                joined += after[0]
                self.values.update(self._values_of(joined))
        run, end = "", None
        for m in [*pieces, None]:
            alike = m is not None and not set(m[0]) & set(_UNITS + ",.")
            if not (alike and end is not None and _SAME_DIGITS.fullmatch(line, end, m.start())):
                if len(run) >= 3:
                    self.spelled += [run, run[:-1]] if line[end - 1] == "이" and len(run) > 3 else [run]  # '일이삼사이에요'의 끝 '이'
                run = ""
            if m is not None:
                run, end = (run + _digits(m[0]), m.end()) if alike else ("", None)

    @staticmethod
    def _is_number(line: str, m: re.Match[str]) -> bool:
        """'이게', '만나서'의 '이', '만'처럼 수가 아닌 글자를 거른다."""
        if m["num"]:
            return True
        if re.match(_NOT_SINO, line[m.start():]):
            return False
        if len(m[0]) > 2 or set(m[0][:-1]) & set(_UNITS) or m[0][1:] in ("일", *_UNITS):
            return True
        if m[0] == "이" and line[m.end():m.end() + 1] == " ":  # '이 건', '이 분'은 '그'의 반대말일 때가 훨씬 많다
            return bool(re.match(r" (?:퍼센트|프로|월|년|층|개월|학년|학기|분기|단계|등급|미터|킬로)", line[m.end():]))
        return bool(re.match(rf" ?(?:{_COUNTERS})", line[m.end():]))

    def _readings(self, m: re.Match[str]) -> Iterator[Decimal]:
        if m["num"] and m["unit"][:1] not in tuple("십백천만억"):  # '3일', '2사람', '3조'의 앞 숫자
            yield Decimal(m["num"].replace(",", ""))
        yield from self._values_of(m[0])

    @staticmethod
    def _values_of(text: str) -> Iterator[Decimal]:
        texts = [text]
        if len(text) > 1 and text[0] in _DIGITS and _DIGITS.get(text[1]) == _DIGITS[text[0]] + 1:  # '이삼십', '삼사일'
            texts += [text[0] + text[2:], text[1] + text[2:]]
        for t in texts:
            while t:
                if (value := _value(t)) is not None:
                    yield value
                # '십오일', '백이'(백이 맞죠)의 끝 글자는 수가 아닐 수 있다. '일이', '사이'에는 수가 없다
                if not (t[-1] in "일조" or (t[-1] == "이" and set(t) & set(_UNITS + "0123456789"))):
                    break
                t = t[:-1]


def said_numbers(line: str) -> list[tuple[int, int]]:
    """한 말에서 수를 말한 자리들의 (시작, 끝). '한 번'의 '한'처럼 하나를 뜻하는 말은 뺀다(수보다 말버릇일 때가 훨씬 많다)."""
    sino = [m.span() for m in _PIECE.finditer(line) if _Heard._is_number(line, m)]
    native = [m.span() for m in _NATIVE.finditer(line) if m[0] not in ("한", "하나", "첫", "하루")]
    return sorted(sino + native)


def unheard_numbers(summary: str, transcript: str) -> list[tuple[int, int]]:
    """요약에서 대본에 나오지 않은 숫자들의 (시작, 끝) 자리. 화자 이름에 든 숫자는 뺀다."""
    names = [re.sub(r"(?<=\D)(?=\d)", " ?", re.escape(name)) + r"(?!\d)" for name in speaker_names(transcript)]
    hidden = re.sub("|".join(names), lambda m: "·" * len(m[0]), summary) if names else summary
    heard = _Heard(transcript)
    return [m.span() for m in _WRITTEN.finditer(hidden) if not heard.has(m[0])]


def same_numbers(line: str, start: int, end: int, other: str, other_start: int, other_end: int) -> bool:
    """line[start:end]에서 말한 수가 모두 other[other_start:other_end]에도 나오는가. '3개'와 '세 개', '공일공'과 '010'은 같다.

    자리 밖의 글은 '세 개'의 '개'처럼 수인지 가리는 데만 쓰고, 거기 있는 수는 견주지 않는다.
    """
    def alone(text: str, a: int, b: int) -> str:
        for x, y in said_numbers(text):
            if y <= a or b <= x:
                text = text[:x] + "·" * (y - x) + text[y:]
        return text

    def match(a: int, b: int) -> bool:
        digits = _digits(line[a:b])  # '삼사', '3사'처럼 값을 읽을 수 없는 꼴도 글자로 견준다
        if digits in written or _Heard(alone(line, a, b)).values & heard.values:
            return True
        return digits.isdecimal() and any(digits == said or (len(digits) >= 3 and len(said) >= 7 and digits in said) for said in heard.spelled)

    heard = _Heard(alone(other, other_start, other_end))
    written = re.findall(rf"[0-9{_UNITS}]+", _digits(other[other_start:other_end]))
    spans = [(a, b) for a, b in said_numbers(line) if a < end and start < b]
    joined = _value("".join(line[a:b] for a, b in spans))  # '백 이십만'처럼 띄어 쓴 한 수
    return bool(spans) and ((len(spans) > 1 and joined in heard.values) or all(match(a, b) for a, b in spans))
