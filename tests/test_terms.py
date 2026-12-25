from pathlib import Path

import pytest

from wav2txt.models import Utterance, Word
from wav2txt.terms import Terms, TermsConflict, TermsError, TermsStore, load_terms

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


@pytest.mark.parametrize(
    ("rule", "spoken", "expected"),
    [
        # 바른 표기 안에 틀린 표기가 들어 있어도 한 번만 고친다 ('S2B 학교장터 학교장터'가 되지 않는다)
        ("S2B 학교장터 = S2B", "네 S2B 상담원입니다", "네 S2B 학교장터 상담원입니다"),
        ("S2B(학교장터) = S2B", "네 S2B에 문의", "네 S2B(학교장터)에 문의"),
        ("홍길동 과장 = 홍길동", "홍길동 홍길동입니다", "홍길동 과장 홍길동 과장입니다"),
        # 한 단어 안에 고칠 곳이 여럿이거나, 앞 단어에서 이어진 표기 뒤에 또 있어도 모두 고친다
        ("S2B = 에스투비, 예스투비", "에스투비/예스투비 중", "S2B/S2B 중"),
        ("S2B = 에스투비\n1인수의 = 일인 수위", "네 일인 수위/에스투비 건", "네 1인수의/S2B 건"),
    ],
)
def test_words_and_text_are_corrected_the_same_way(rule: str, spoken: str, expected: str) -> None:
    terms = Terms.parse(rule)
    ws = words(*((t, float(i), i + 0.5) for i, t in enumerate(spoken.split())))
    assert terms.apply_text(spoken) == expected
    assert " ".join(w.text for w in terms.apply_words(ws)) == expected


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


def test_spaces_and_commas_between_words_do_not_matter():
    terms = Terms.parse("안녕하십니까 S2B = 안녕하십니까 유튜브")
    for text in ("안녕하십니까 유튜브입니다", "안녕하십니까, 유튜브입니다", "안녕하십니까유튜브입니다"):
        assert terms.apply_text(text) == "안녕하십니까 S2B입니다"
    assert terms.apply_text("그 유튜브 봤어요") == "그 유튜브 봤어요"


def test_default_file_next_to_the_model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("wav2txt.terms.TERMS_FILE", "terms.txt")
    models = tmp_path / "models"
    assert load_terms(None, models) is None  # 파일이 없으면 사전 없이
    (tmp_path / "terms.txt").write_text("S2B = 에스투비\n", encoding="utf-8")
    assert load_terms(None, models).apply_text("에스투비") == "S2B"
    assert load_terms("none", models) is None
    (tmp_path / "env.txt").write_text("K에듀파인 = 케이에듀파인\n", encoding="utf-8")
    monkeypatch.setenv("WAV2TXT_TERMS", str(tmp_path / "env.txt"))
    assert load_terms(None, models).apply_text("에스투비") == "에스투비"  # 환경 변수가 기본 위치보다 먼저
    (tmp_path / "terms.txt").write_text("틀린 줄\n", encoding="utf-8")
    monkeypatch.delenv("WAV2TXT_TERMS")
    with pytest.raises(TermsError, match="형식"):  # 기본 위치라도 틀린 파일을 조용히 넘기지 않는다
        load_terms(None, models)


FILE = """# 머리말 주석

S2B = 에스투비, 예스투비  # 회사 이름
1인수의 = 일인 수위
# 가운데 주석
수의계약 = 수위 계약
"""


def test_save_keeps_comments_and_order(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text(FILE, encoding="utf-8")
    store = TermsStore(path)
    terms, version, error = store.state()
    assert error is None and terms.entries[0] == ("S2B", ["에스투비", "예스투비"])
    store.save([("새말", ["세말"]), ("S2B", ["에스투비", " 유스투  비 "]), ("수의계약", ["수위 계약"])], version)
    assert path.read_text(encoding="utf-8") == """# 머리말 주석

S2B = 에스투비, 유스투 비  # 회사 이름
# 가운데 주석
수의계약 = 수위 계약
새말 = 세말
"""
    assert store.current().apply_text("유스투비 세말") == "S2B 새말"
    assert [p.name for p in tmp_path.iterdir()] == ["terms.txt"]  # 임시 파일을 남기지 않는다


def test_same_correct_form_twice_is_merged(tmp_path):
    store = TermsStore(tmp_path / "terms.txt")
    store.save([("S2B", ["에스투비"]), ("S2B", ["예스투비", "에스투비"]), ("", ["", " "])], "")
    assert store.current().entries == [("S2B", ["에스투비", "예스투비"])]
    assert (tmp_path / "terms.txt").read_text(encoding="utf-8").startswith("# wav2txt")  # 새 파일에는 쓰는 법을 적는다


@pytest.mark.parametrize(
    "entry, message",
    [(("", ["가나"]), "바른 표기가 비어"), (("가나", []), "틀린 표기가 비어"), (("가나", ["다"]), "한 글자"),
     (("가=나", ["다라"]), "쓸 수 없는"), (("가나", ["다#라"]), "쓸 수 없는"), (("가나", ["에스투비"]), "두 곳")],
)
def test_bad_entries_never_reach_the_file(tmp_path, entry, message):
    path = tmp_path / "terms.txt"
    path.write_text(FILE, encoding="utf-8")
    store = TermsStore(path)
    with pytest.raises(TermsError, match=message) as err:
        store.save([("S2B", ["에스투비"]), entry], store.state()[1])
    assert "줄 " not in str(err.value) and path.read_text(encoding="utf-8") == FILE


def test_outside_edits_are_picked_up_and_protected(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text(FILE, encoding="utf-8")
    store = TermsStore(path)
    _, version, _ = store.state()
    path.write_text("S2B = 스투비\n", encoding="utf-8")
    assert store.current().apply_text("스투비") == "S2B"
    with pytest.raises(TermsConflict):
        store.save([("S2B", ["에스투비"])], version)
    path.write_text("깨진 줄\n", encoding="utf-8")
    terms, version, error = store.state()
    assert terms.apply_text("스투비") == "S2B" and "형식" in error  # 고칠 때까지 마지막으로 읽은 사전을 쓴다
    with pytest.raises(TermsError, match="덮어쓰지"):
        store.save([("S2B", ["에스투비"])], version)
    path.unlink()
    assert store.state() == (None, "", None)


def test_save_keeps_links_and_reports_unwritable_folder(tmp_path):
    real = tmp_path / "shared" / "real.txt"
    real.parent.mkdir()
    real.write_text(FILE, encoding="utf-8")
    link = tmp_path / "terms.txt"
    link.symlink_to(real)
    store = TermsStore(link)
    store.save([("S2B", ["에스투비"])], store.state()[1])
    assert link.is_symlink() and "1인수의" not in real.read_text(encoding="utf-8")
    real.parent.chmod(0o555)
    try:
        with pytest.raises(TermsError, match="저장하지 못했습니다"):
            store.save([("S2B", ["예스투비"])], store.state()[1])
    finally:
        real.parent.chmod(0o755)


@pytest.mark.parametrize(
    "rule, text, fixed",
    [
        ("나라장터 = 나라 장터", "나라 장터에서", "나라장터에서"),  # 띄어쓰기만 다른 표기
        ("나라 장터 = 나라장터", "나라장터에서", "나라 장터에서"),
        ("나라 장터 = 나라장터", "나라 장터에서", "나라 장터에서"),
        ("1인수의 = 일인수위, 일인 수위", "일인 수위로 일인수위로", "1인수의로 1인수의로"),  # 붙여 쓴 표기를 먼저 적어도
    ],
)
def test_spacing_variants_are_all_corrected(rule, text, fixed):
    terms = Terms.parse(rule)
    assert terms.apply_text(text) == fixed
    words = terms.apply_words([Word(t, i, i + 1) for i, t in enumerate(text.split())])
    assert " ".join(w.text for w in words) == fixed


def test_unreadable_terms_path_is_a_clear_error(tmp_path):
    with pytest.raises(TermsError, match="읽을 수 없습니다"):
        load_terms(str(tmp_path))  # 파일이 아니라 폴더


def test_store_recovers_when_the_file_becomes_readable_again(tmp_path, monkeypatch):
    path = tmp_path / "terms.txt"
    path.write_text("S2B = 에스투비\n", encoding="utf-8")
    store = TermsStore(path)
    assert store.state()[2] is None
    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
        assert "읽을 수 없습니다" in store.state()[2]
        assert len(store.current()) == 1  # 그동안은 마지막으로 읽은 사전을 쓴다
    assert store.state()[2] is None


@pytest.mark.parametrize(
    "rule, right",
    [
        ("S2B 학교장터 = S2B", "S2B 학교장터에서 샀어요"),
        ("1인 수의계약 = 수의계약", "네, 1인 수의계약으로 해요"),
        ("1인 수의계약 = 1인수의계약, 수의계약", "네, 1인 수의계약으로 해요"),
        ("S2B(학교장터) = S2B", "S2B(학교장터) 화면"),
        ("S2B mall = S2B", "두 S2B malls 화면"),
    ],
)
def test_text_that_is_already_right_is_left_alone(rule, right):
    # 바른 표기 안에 틀린 표기가 들어 있으면, 이미 바른 말을 또 고쳐 'S2B 학교장터 학교장터에서'가 됐다
    terms = Terms.parse(rule)
    assert terms.apply_text(right) == right
    ws = words(*((t, float(i), i + 0.5) for i, t in enumerate(right.split())))
    assert list(terms.apply_words(ws)) == list(ws)  # 고칠 것이 없으면 단어를 합치지도 않는다


def test_right_form_protects_only_itself():
    terms = Terms.parse("S2B 학교장터 = S2B, S2B 학교장터몰")
    assert terms.apply_text("S2B 학교장터몰하고 S2B 그리고 s2b학교장터") == "S2B 학교장터하고 S2B 학교장터 그리고 S2B 학교장터"
    chained = Terms.parse("나라장터 종합쇼핑몰 = 종합쇼핑몰\n조달청 쇼핑몰 = 나라장터 종합쇼핑몰")
    assert chained.apply_text("나라장터 종합쇼핑몰") == "조달청 쇼핑몰"  # 다른 줄에 틀린 표기로 적었으면 그 줄을 따른다


@pytest.mark.parametrize(
    "rules, spoken, right",
    [
        # 사전에는 화면에서 본 말(이미 고친 표기)을 틀린 표기로 적는다. 받아쓴 글자에는 그 표기가 없어 규칙이 쓰이지 않았다
        ("S2B = 예스투비, 에스투비\nS2B 학교장터 = S2B 학교 장터", "예스투비 학교 장터에서", "S2B 학교장터에서"),
        ("S2B 학교장터 = S2B 학교 장터\nS2B = 예스투비", "우리 예스투비 학교장터", "우리 S2B 학교장터"),
        ("S2B = 예스투비\n학교장터 = 학교 장타\n학교장터 S2B = S2B 학교장터", "예스투비 학교 장타", "학교장터 S2B"),
        ("S2B = 예스투비\n학교장터 = S2B", "예스투비 그리고 S2B", "학교장터 그리고 학교장터"),
        # 그래도 두 번 고치지는 않는다
        ("S2B = 예스투비\nS2B 학교장터 = S2B", "예스투비 학교장터하고 예스투비", "S2B 학교장터하고 S2B 학교장터"),
        ("가나 = 다라\n다라 = 가나", "가나 다라", "다라 가나"),  # 서로 맞바꾸는 규칙은 적힌 그대로
    ],
)
def test_wrong_form_may_contain_another_right_form(rules, spoken, right):
    terms = Terms.parse(rules)
    assert terms.apply_text(spoken) == right
    fixed = terms.apply_words(words(*((t, float(i), i + 0.5) for i, t in enumerate(spoken.split()))))
    assert " ".join(w.text for w in fixed) == right


@pytest.mark.parametrize(
    "file, change, saved",
    [
        # 같은 바른 표기가 두 줄이면 두 줄과 주석을 그대로 둔다
        ("S2B = 에스투비  # 회사\nS2B = 유스투비  # 통화에서 추가\n", {}, "S2B = 에스투비  # 회사\nS2B = 유스투비  # 통화에서 추가\n"),
        ("S2B = 에스투비  # 회사\nS2B = 유스투비  # 통화\n", {"S2B": ("S2B", ["에스투비", "예스투비"])}, "S2B = 에스투비, 예스투비  # 회사\n"),
        # 바른 표기를 고치면 그 자리에서 고친다
        ("1인수의 = 일인 수위  # 계약\n나라 = 나리\n", {"1인수의": ("1인 수의", ["일인 수위", "일인수이"])}, "1인 수의 = 일인 수위, 일인수이  # 계약\n나라 = 나리\n"),
        # 틀린 표기를 모두 새로 적어도 자리와 주석이 남는다
        ("S2B = 에스투비  # 회사\n나라 = 나리\n", {"S2B": ("S2B", ["예스투비"])}, "S2B = 예스투비  # 회사\n나라 = 나리\n"),
        # 고치지 않은 줄은 띄어쓰기까지 그대로 둔다
        ("S2B  학교장터=학교장타 ,학교 장터   #메모\n나라 = 나리\n", {"나라": ("나라", ["나래"])}, "S2B  학교장터=학교장타 ,학교 장터   #메모\n나라 = 나래\n"),
    ],
)
def test_saving_changes_only_the_edited_lines(file, change, saved, tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text(file, encoding="utf-8")
    store = TermsStore(path)
    terms, version, _ = store.state()
    store.save([*(change.get(c, (c, v)) for c, v in terms.entries), ("새말", ["세말"])], version)
    assert path.read_text(encoding="utf-8") == saved + "새말 = 세말\n"
