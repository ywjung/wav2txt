"""확인할 곳: 자신 없는 숫자, 대본에 없는 말, 스쳐 간 목소리, 요약에만 있는 숫자를 시각과 함께 찾는다 (대화는 지어냈다)."""

import re
from pathlib import Path

import wav2txt
from wav2txt.checks import DOUBT, doubts, missing_speech
from wav2txt.checks import find_checks as find_checks_in
from wav2txt.checks import summary_checks
from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.render import name_speakers, render_txt, replace_names


def said(speaker, start, *words):
    """한 줄. 단어는 '글자' 또는 ('글자', 확신도)이고 1초에 하나씩 말한다."""
    pairs = [w if isinstance(w, tuple) else (w, 0.95) for w in words]
    made = tuple(Word(text, start + i, start + i + 0.9, sure) for i, (text, sure) in enumerate(pairs))
    return Utterance(speaker, start, start + len(made), " ".join(t for t, _ in pairs), made)


def result(*lines, turns=None, **more):
    words = [w for u in lines for w in u.words]
    return Result(list(lines), words, turns or [Turn(u.start, u.end, u.speaker) for u in lines], 60.0, **more)


def doubtful(line, number):
    return [(d.start, d.text) for d in doubts([line]) if d.number == number]


def test_only_numbers_the_model_was_unsure_of_are_picked():
    line = said("고객", 10, ("의자", 0.2), ("스무", 0.3), "개를", ("3월", 0.4), "2일에", ("백이십만", 0.5), ("원이요.", 0.2))
    assert doubtful(line, True) == [(11, "스무"), (13, "3월"), (15, "백이십만")]


def test_number_said_in_pieces_is_one_place():
    line = said("고객", 0, "번호는", ("공일공", 0.5), ("1234", 0.3), ("5678이고요.", 0.4), "네", ("7층", 0.1))
    assert doubtful(line, True) == [(1, "공일공 1234 5678이고요."), (5, "7층")]


def test_words_that_only_look_like_numbers_are_not_numbers():
    line = said("상담원", 0, ("이번", 0.1), ("일단", 0.1), ("만나서", 0.1), ("한", 0.1), "번", ("하나", 0.1))
    assert doubtful(line, True) == []


def test_unsure_words_leave_out_numbers_fillers_and_words_without_a_score():
    line = said("고객", 0, ("네,", 0.1), ("음", 0.1), ("등받이가", 0.4), ("3개", 0.2), ("푸른가구", None), ("흔들려요.", DOUBT))
    assert doubtful(line, False) == [(2, "등받이가")]


def test_unsure_words_next_to_each_other_are_one_place_with_the_words_around():
    line = said("고객", 0, "어제", "산", "의자가", "하나", "있는데", "그게", "자꾸", ("등받이가", 0.4), ("흔들흔들", 0.3), ("3번이나", 0.2), "그래서", "전화를", "드렸는데요")
    places = doubts([line])
    assert [(d.start, d.end, d.text, d.number) for d in places] == [(7, 8.9, "등받이가 흔들흔들", False), (9, 9.9, "3번이나", True)]
    assert places[0].around == "… 의자가 하나 있는데 그게 자꾸 등받이가 흔들흔들 3번이나 그래서 전화를 드렸는데요"


def test_the_page_and_the_report_call_the_same_words_unsure():
    page = (Path(wav2txt.__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")
    assert float(re.search(r"const DOUBT = ([\d.]+)", page)[1]) == DOUBT


def test_speech_without_words_is_found_only_when_long_enough():
    words = [Word("네", 0.0, 1.0), Word("맞아요", 3.0, 4.0), Word("그럼", 4.8, 5.5)]
    # 1.2~2.8초에 말이 있었지만 단어가 없다. 4.0~4.8초의 빈틈은 짧아서 넘어간다
    assert missing_speech([Turn(0, 5.5, "화자1")], words) == [(1.2, 2.8)]
    assert missing_speech([Turn(0, 1.0, "화자1"), Turn(3.0, 5.5, "화자1")], words) == []  # 조용한 곳은 빠진 말이 아니다
    assert missing_speech([Turn(10, 12, "화자2")], words) == [(10, 12)]


def find_checks(made, **more):
    return find_checks_in(made, replace_names(made.utterances, made.roles), **more)


def titles(checks):
    return [c.title for c in checks]


CALL = [
    said("화자1", 0, "안녕하세요.", "푸른가구", "고객센터입니다.", "무엇을", "도와드릴까요?"),
    said("화자2", 5, "의자", "3개를", "샀어요."),
    said("화자1", 8, "확인해", "드리겠습니다."),
    said("화자2", 10, "네."),
]


def test_nothing_to_check_in_a_clean_call():
    assert find_checks(result(*CALL)) == []


def test_a_passing_voice_in_a_call_is_reported_with_its_places():
    checks = find_checks(result(*CALL, said("화자3", 30, "저기요."), said("화자1", 32, "네.")))
    assert titles(checks) == ["다른 목소리"]
    assert checks[0].fact == "화자3 1줄" and [p.at for p in checks[0].places] == [30]


def test_a_meeting_of_many_is_not_a_problem_but_a_lone_speaker_may_be():
    meeting = [said(f"화자{i}", i * 3, "안건을", "봅시다.") for i in range(1, 5)]
    assert find_checks(result(*meeting)) == []
    alone = result(said("화자1", 0, "언제", "오시나요?", "금요일이요."))
    assert titles(find_checks(alone)) == ["화자 1명"]
    assert find_checks(alone, one_speaker_expected=True) == []  # --num-speakers 1


def test_numbers_only_the_summary_has_are_shown_as_written():
    checks = summary_checks("[문의 내용]\n의자 3개를 5월에 삼", render_txt(CALL))
    assert titles(checks) == ["요약에만 있는 숫자"]
    assert [(p.at, p.text) for p in checks[0].places] == [(None, "5")]


def test_places_heard_differently_the_second_time_come_first():
    line = said("화자2", 20, ("7층이고요.", 0.2), "그", ("등받이가", 0.3), "자꾸", ("3번이나", 0.2), "정말", ("흔들려요", 0.2))
    turns = [Turn(u.start, u.end, u.speaker) for u in [*CALL, line]] + [Turn(40, 43, "화자2"), Turn(50, 53, "화자2")]
    checks = find_checks(result(*CALL, line, turns=turns, second={20: "1층이고요", 22: "", 40: "여보세요"}))
    assert titles(checks) == ["다르게 들린 숫자", "다르게 들린 말", "자신 없는 숫자", "대본에 없는 말소리"]
    assert [(p.at, p.text, p.again) for c in checks[:2] for p in c.places] == [(20, "7층이고요.", "1층이고요"), (22, "등받이가", "")]
    assert "등받이가 자꾸" in checks[1].places[0].around
    assert [(p.at, p.text, p.again) for p in checks[2].places] == [(24, "3번이나", None)]  # 두 번 같게 들렸다
    assert [(p.at, p.text) for p in checks[3].places] == [(40, "여보세요"), (50, "")]


def test_everything_found_is_listed_with_the_worst_first():
    lines = [*CALL, said("화자2", 20, ("7층이고요.", 0.2)), said("화자3", 30, "저기요."), said("화자1", 32, "네.")]
    turns = [Turn(u.start, u.end, u.speaker) for u in lines] + [Turn(40, 43, "화자2")]
    checks = find_checks(result(*lines, turns=turns, warnings=["화자 분리에 실패했습니다."]))
    assert titles(checks) == ["주의", "자신 없는 숫자", "대본에 없는 말소리", "다른 목소리"]
    assert all(c.why for c in checks)


def test_names_given_by_the_user_tell_who_is_passing_by():
    made = result(said("화자1", 0, "네."), said("화자2", 1, "여보세요."), said("화자3", 2, "저기요."))
    assert titles(find_checks_in(made, name_speakers(made.utterances, ["상담원", "고객"]))) == ["다른 목소리"]
    assert find_checks_in(made, name_speakers(made.utterances, ["김하늘", "박바다", "이구름"])) == []


def test_a_recording_without_speech_is_worth_a_look():
    assert titles(find_checks(Result([], [], [], 60.0))) == ["말소리 없음"]
