import random
import time
from pathlib import Path

import pytest

from wav2txt.models import Utterance, Word
from wav2txt.terms import Terms, TermsConflict, TermsError, TermsStore, load_terms, rewrite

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


@pytest.mark.parametrize(
    ("heard", "right"),
    [
        ("지투비 말고 학교 장터에서 견적 요청을 했어요", "G2B 말고 학교장터에서 견적요청을 했어요"),
        ("에드투비 학교 장터 고객센터입니다", "S2B 학교장터 고객센터입니다"),
        ("K 에듀바인에서 품위서를 올렸습니다", "K-에듀파인에서 품의서를 올렸습니다"),  # 두 줄을 이어 고친다
        ("일인수에로 진행하면 됩니다", "1인수의로 진행하면 됩니다"),
        ("수익 계약 각서도 내야 하나요", "수의계약각서도 내야 하나요"),
        ("수의 계약 배제 사유에 해당합니다", "수의계약 배제사유에 해당합니다"),
        ("안내공 고문을 올렸고 제안 내 공고도 했습니다", "안내공고문을 올렸고 재안내공고도 했습니다"),
        ("접격 여부를 확인하고 석격 심사 서류를 냈습니다", "적격여부를 확인하고 적격심사 서류를 냈습니다"),
        ("전자세금 계산서를 발행했어요", "전자세금계산서를 발행했어요"),
        ("홈텍스에서 통장 자본을 뽑았어요", "홈택스에서 통장 사본을 뽑았어요"),
        # 법령 이름은 국가법령정보센터의 띄어쓰기를 따른다
        ("팔로 지원법에 따라 삽니다", "판로지원법에 따라 삽니다"),
        ("공유재산 및 물품관리법 시행 규칙을 보세요", "공유재산 및 물품 관리법 시행규칙을 보세요"),
        ("중증 장애인 생산품 우선 구매 특별법이 있습니다", "중증장애인생산품 우선구매 특별법이 있습니다"),
        ("순간기 안전 관리법과 학교 복권법을 찾아요", "승강기 안전관리법과 학교보건법을 찾아요"),
        ("제삼자 단가 계약이나 영역 계약으로 하세요", "제3자 단가계약이나 용역계약으로 하세요"),
        ("제공 고입찰에서 단독 음찰이 됐어요", "재공고입찰에서 단독 응찰이 됐어요"),
        ("아자 보수 보증금하고 간접 로무비요", "하자보수보증금하고 간접노무비요"),
        ("사대보험 완납 증명서는 어디에 올리죠", "4대보험 완납증명서는 어디에 올리죠"),
    ],
)
def test_example_dictionary_fixes_s2b_terms(heard: str, right: str) -> None:
    assert Terms.load(EXAMPLE).apply_text(heard) == right


@pytest.mark.parametrize(
    "sentence",
    [
        # 측정에서 자주 나왔지만 일반 말이라 사전에 넣지 않은 표기들 (사전 파일 머리말에 적어 두었다)
        "제 입찰 건은 언제 열리나요",
        "예전 가격이 더 쌌어요",
        "인수위에서 연락이 왔습니다",
        "이인수에게 전달해 주세요",
        "그 일이 있은 후에 계약했습니다",
        "검사 점수가 나왔습니다",
        "소액 수익이 났습니다",
        "투자율이 높네요",
        "계속 이 계약을 유지할게요",
        "화재 예방법을 알려 주세요",
        "보증금은 현금, 보증서 다 됩니다",
        "청소 영역이 어디까지인가요",
        "특히 시방서를 잘 보세요",
        "우선 구매하시고 연락 주세요",
        "녹색 제품으로 바꿔 주세요",
        # 사전의 표기와 앞부분이 겹치는 보통 말
        "유튜브에서 봤어요",
        "자료 제공 고맙습니다",
        "수익이 나면 계약하겠습니다",
        "학교 장소가 어디죠",
        "S2B 학교장터에서 수의계약으로 했습니다",  # 이미 바른 글
    ],
)
def test_example_dictionary_leaves_ordinary_words_alone(sentence: str) -> None:
    assert Terms.load(EXAMPLE).apply_text(sentence) == sentence


def test_example_dictionary_keeps_its_own_right_forms() -> None:
    terms = Terms.load(EXAMPLE)
    assert len(terms.entries) > 300
    assert all(terms.sections[canonical] for canonical, _ in terms.entries)  # 화면에서 묶음별로 볼 수 있게 모두 제목 아래에 둔다
    for canonical, variants in terms.entries:
        assert terms.apply_text(f"{canonical}입니다") == f"{canonical}입니다"
        for variant in variants:  # 적어 둔 표기는 모두 그 줄의 바른 표기가 된다
            assert terms.apply_text(f"{variant}입니다") == f"{canonical}입니다", variant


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


SECTIONED = """# 사전 설명
S2B = 에스투비

# ── 법령 ─────────
지방계약법 = 지방 계약법
# 메모 - 제목이 아니다
근로기준법 = 근로 기준법
"""


def test_terms_know_their_section():
    terms = Terms.parse(SECTIONED + "# == 견적 ==\n견적요청 = 견적 요청\nS2B = 예스투비\n")
    assert terms.sections == {"지방계약법": "법령", "근로기준법": "법령", "견적요청": "견적"}  # 첫 줄이 있는 묶음


def test_added_terms_get_their_own_section():
    # 묶음으로 나눈 사전에 새 용어를 그냥 끝에 붙이면 마지막 묶음('법령')에 섞인다
    kept = [("S2B", ["에스투비"]), ("지방계약법", ["지방 계약법"]), ("근로기준법", ["근로 기준법"])]
    once = rewrite(SECTIONED, [*kept, ("학교장터", ["학교 장터"])])
    assert once == SECTIONED + "\n# ── 직접 추가한 용어 ──\n학교장터 = 학교 장터\n"
    twice = rewrite(once, [*kept, ("학교장터", ["학교 장터"]), ("검수", ["검쑤"])])
    assert twice == once + "검수 = 검쑤\n"  # 제목은 한 번만 넣는다
    assert Terms.parse(twice).sections["검수"] == "직접 추가한 용어"
    assert rewrite("S2B = 에스투비\n", [("S2B", ["에스투비"]), ("검수", ["검쑤"])]) == "S2B = 에스투비\n검수 = 검쑤\n"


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


def big_dictionary(count: int, like_s2b: bool = False) -> tuple[str, list[tuple[str, list[str]]]]:
    """항목이 count개인 사전 파일 내용과 그 항목들. 임의의 한글 낱말로 만들어 늘 같은 내용이 나온다.

    like_s2b: examples/terms-s2b.txt처럼 만든다. 틀린 표기의 하나는 바른 표기를 띄어 쓴 것이고('견적요청 = 견적 요청'),
    넷 중 하나는 앞의 용어에 말을 덧붙인 긴 용어다('견적요청' 다음의 '견적요청서').
    """
    rng = random.Random(count)

    def word(length: int) -> str:
        return "".join(chr(rng.randrange(0xAC00, 0xD7A4)) for _ in range(length))

    def spaced(text: str) -> str:
        cut = rng.randint(1, len(text) - 1)
        return f"{text[:cut]} {text[cut:]}"

    entries: list[tuple[str, list[str]]] = []
    for _ in range(count):
        if like_s2b:
            longer = entries and rng.random() < 0.25
            canonical = rng.choice(entries)[0] + word(rng.randint(1, 3)) if longer else word(rng.randint(3, 6))
            entries.append((canonical, [spaced(canonical), *([word(rng.randint(3, 6))] if rng.random() < 0.6 else [])]))
        else:
            variants = [word(rng.randint(3, 6)) for _ in range(rng.randint(2, 4))]
            entries.append((word(rng.randint(2, 6)), [spaced(v) if rng.random() < 0.5 else v for v in variants]))
    return "".join(f"{c} = {', '.join(v)}\n" for c, v in entries), entries


def seconds(run) -> float:
    started = time.perf_counter()
    run()
    return time.perf_counter() - started


@pytest.mark.parametrize("like_s2b", [False, True])
def test_a_large_dictionary_is_read_quickly(like_s2b):
    # 항목 3,000개를 읽는 데 10초가 걸렸다(틀린 표기마다 정규식을 새로 만들었다). 저장할 때마다 이만큼 멈췄다
    text, _ = big_dictionary(3000, like_s2b)
    assert seconds(lambda: Terms.parse(text)) < 1.0


@pytest.mark.parametrize("like_s2b", [False, True])
def test_a_large_dictionary_corrects_every_entry_quickly(like_s2b):
    text, entries = big_dictionary(3000, like_s2b)
    terms = Terms.parse(text)
    spoken = " ".join(f"{v}에서는" for _, variants in entries for v in variants)
    right = " ".join(f"{c}에서는" for c, variants in entries for _ in variants)
    assert terms.apply_text(spoken) == right
    # 1시간 분량(약 8천 단어)을 고치는 데 0.5초가 걸렸다. 마이크 받아쓰기는 화면을 고칠 때마다 전체를 다시 고친다
    rng = random.Random(1)
    hour = " ".join(rng.choice(entries)[1][0] if rng.random() < 0.03 else chr(rng.randrange(0xAC00, 0xD7A4)) * 2 for _ in range(8000))
    assert seconds(lambda: terms.apply_text(hour)) < 0.15


def test_saving_a_large_dictionary_is_quick(tmp_path):
    # 화면에서 항목 하나를 고쳐 저장하면 사전 전체를 다시 읽는다. 3,000개에서 20초가 걸렸다
    text, entries = big_dictionary(3000)
    path = tmp_path / "terms.txt"
    path.write_text(text, encoding="utf-8")
    store = TermsStore(path)
    _, version, _ = store.state()
    changed = [(c, [*v, "새로넣은말"] if i == 1500 else v) for i, (c, v) in enumerate(entries)]
    assert seconds(lambda: store.save(changed, version)) < 2.5
    assert store.current().apply_text("새로넣은말은") == f"{entries[1500][0]}은"
    assert path.read_text(encoding="utf-8").count("\n") == 3000  # 줄 수는 그대로


def test_rewriting_a_very_large_file_is_quick():
    # 항목마다 파일의 모든 줄을 다시 훑어, 20,000줄에서 6초가 걸렸다
    text, entries = big_dictionary(20000)
    changed = [(c, [*v, "새로넣은말"] if i == 7 else v) for i, (c, v) in enumerate(entries)]
    written: list[str] = []
    assert seconds(lambda: written.append(rewrite(text, changed))) < 1.0
    assert written[0].splitlines()[7].endswith(", 새로넣은말") and written[0].count("\n") == 20000
