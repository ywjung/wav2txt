from pathlib import Path

import pytest

from wav2txt.models import Utterance, Word
from wav2txt.terms import Terms, TermsError, load_terms

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "terms-s2b.txt"

SAMPLE = """
# 주석
S2B = 에스투비, 예스투비, 에스투  # 줄 끝 주석
1인수의 = 일인 수위, 일인수이
"""


def words(*items: tuple[str, float, float]) -> list[Word]:
    return [Word(t, s, e) for t, s, e in items]


def test_parse_and_apply_text() -> None:
    terms = Terms.parse(SAMPLE)
    assert len(terms) == 5
    assert terms.apply_text("안녕하십니까 예스투비 홍길동입니다") == "안녕하십니까 S2B 홍길동입니다"
    assert terms.apply_text("에스투비에서는 계속") == "S2B에서는 계속"  # 조사는 남긴다
    assert terms.apply_text("일인수위로 입찰") == "1인수의로 입찰"  # 띄어쓰기 없어도
    assert terms.apply_text("일인 수위로 입찰") == "1인수의로 입찰"
    assert terms.apply_text("하에스투비") == "하에스투비"  # 단어 가운데는 건드리지 않는다


def test_longer_variant_wins() -> None:
    terms = Terms.parse(SAMPLE)
    assert terms.apply_text("에스투비") == "S2B"  # '에스투'만 바꿔 'S2B비'가 되지 않는다


def test_latin_case_insensitive_and_boundary() -> None:
    terms = Terms.parse("S2B = s 2 b, STB")
    assert terms.apply_text("s2b 로그인, Stb의") == "S2B 로그인, S2B의"
    assert terms.apply_text("STBX") == "STBX"  # 영문 단어 중간에서 끝나면 고치지 않는다


def test_apply_words_merges_split_variant() -> None:
    terms = Terms.parse(SAMPLE)
    ws = words(("네", 0.0, 0.2), ("일인", 0.3, 0.6), ("수위로", 0.6, 1.0), ("입찰", 1.1, 1.4))
    fixed = terms.apply_words(ws)
    assert [w.text for w in fixed] == ["네", "1인수의로", "입찰"]
    assert (fixed[1].start, fixed[1].end) == (0.3, 1.0)


def test_apply_words_keeps_punctuation() -> None:
    terms = Terms.parse(SAMPLE)
    fixed = terms.apply_words(words(("안녕하십니까,", 0.0, 1.0), ("예스투비,", 1.0, 1.5)))
    assert [w.text for w in fixed] == ["안녕하십니까,", "S2B,"]


def test_apply_utterances_updates_text_and_words() -> None:
    terms = Terms.parse(SAMPLE)
    ws = tuple(words(("예스투비", 0.0, 0.5), ("홍길동입니다.", 0.5, 1.2)))
    u = Utterance("화자1", 0.0, 1.2, "예스투비 홍길동입니다.", words=ws, overlap=("화자2",))
    (fixed,) = terms.apply([u])
    assert fixed.text == "S2B 홍길동입니다."
    assert [w.text for w in fixed.words] == ["S2B", "홍길동입니다."]
    assert fixed.overlap == ("화자2",)
    no_words = Utterance("화자1", 0.0, 1.0, "에스투비 안내")
    assert terms.apply([no_words])[0].text == "S2B 안내"


def test_errors() -> None:
    with pytest.raises(TermsError, match="형식"):
        Terms.parse("S2B 에스투비")
    with pytest.raises(TermsError, match="두 곳"):
        Terms.parse("S2B = 에스투비\nSTB = 에스 투비")


def test_load_terms_from_env(tmp_path, monkeypatch) -> None:
    path = tmp_path / "terms.txt"
    path.write_text("﻿S2B = 에스투비\n", encoding="utf-8")  # BOM이 있어도 읽는다
    monkeypatch.setenv("WAV2TXT_TERMS", str(path))
    terms = load_terms(None)
    assert terms is not None and terms.apply_text("에스투비") == "S2B"
    monkeypatch.delenv("WAV2TXT_TERMS")
    assert load_terms(None) is None
    with pytest.raises(TermsError, match="없습니다"):
        load_terms(str(tmp_path / "missing.txt"))


def test_example_file_is_valid() -> None:
    terms = Terms.load(EXAMPLE)
    assert terms.apply_text("안녕하십니까 예스토비 홍길동입니다") == "안녕하십니까 S2B 홍길동입니다"
    assert terms.apply_text("이인 수위도 가능") == "2인수의도 가능"
