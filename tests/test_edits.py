import pytest

from wav2txt.edits import Part, edit_line, read_parts
from wav2txt.models import Utterance, Word


def line(text, start=10.0, step=1.0, speaker="화자1", overlap=()):
    words = tuple(Word(t, start + i * step, start + (i + 1) * step) for i, t in enumerate(text.split()))
    return Utterance(speaker, words[0].start, words[-1].end, text, words, overlap)


def times(u):
    return [(w.text, round(w.start, 2), round(w.end, 2)) for w in u.words]


def test_a_new_speaker_keeps_the_words_as_they_are():
    u = line("네 알겠습니다", overlap=("화자2",))
    (out,) = edit_line(u, [Part("화자2")])
    assert (out.speaker, out.text, out.words) == ("화자2", u.text, u.words)
    assert out.overlap == ()  # 자기 자신과 함께 말했다고 적지 않는다


def test_words_that_stay_keep_their_time():
    (out,) = edit_line(line("의자를 새개 보내 주세요"), [Part("화자1", "의자를 세 개 보내 주세요")])
    assert out.text == "의자를 세 개 보내 주세요"
    # 두 단어가 된 자리는 원래 단어의 시간을 나눠 갖는다
    assert times(out) == [("의자를", 10, 11), ("세", 11, 11.5), ("개", 11.5, 12), ("보내", 12, 13), ("주세요", 13, 14)]
    assert (out.start, out.end) == (10, 14)


def test_a_line_starts_where_its_first_remaining_word_starts():
    (out,) = edit_line(line("네 의자를 보내 주세요"), [Part("화자1", "의자를 보내")])
    assert (out.start, out.end) == (11, 13)


def test_corrected_words_take_the_place_of_the_wrong_ones():
    (out,) = edit_line(line("네 박하는이요 의자 새개요"), [Part("화자1", "네, 박하늘이에요. 의자 세 개요")])
    assert times(out) == [("네,", 10, 11), ("박하늘이에요.", 11, 12), ("의자", 12, 13), ("세", 13, 13.33), ("개요", 13.33, 14)]


def test_added_words_fit_in_the_gap_and_stay_in_order():
    u = Utterance("화자1", 0, 5, "네 주세요", (Word("네", 0, 1), Word("주세요", 3, 5)))
    (out,) = edit_line(u, [Part("화자1", "아 네 보내 주세요 꼭")])
    assert times(out) == [("아", 0, 0), ("네", 0, 1), ("보내", 1, 3), ("주세요", 3, 5), ("꼭", 5, 5)]


def test_a_line_can_be_split_between_two_people():
    u = line("성함이 어떻게 되세요 박하늘이요 네", overlap=("화자2", "화자3"))
    out = edit_line(u, [Part("화자1", "성함이 어떻게 되세요?"), Part("화자2", "박하늘이요."), Part("화자1", "네")])
    assert [(x.speaker, x.text, x.start, x.end) for x in out] == [
        ("화자1", "성함이 어떻게 되세요?", 10, 13), ("화자2", "박하늘이요.", 13, 14), ("화자1", "네", 14, 15)]
    assert [x.overlap for x in out] == [("화자3",)] * 3  # 화자2의 말은 이제 따로 적혀 있다


def test_a_line_without_word_times_is_divided_by_length():
    out = edit_line(Utterance("화자1", 0, 10, "가나다 라마"), [Part("화자1", "가나다"), Part("화자2", "라마")])
    assert [(x.text, x.start, x.end) for x in out] == [("가나다", 0, 6), ("라마", 6, 10)]


def test_an_emptied_line_is_kept_as_an_empty_one():
    (out,) = edit_line(line("음 어"), [Part("화자1", "")])
    assert (out.text, out.words, out.start, out.end) == ("", (), 10, 12)


def test_parts_are_read_from_the_request():
    speakers = ["화자1", "화자 미상"]
    assert read_parts(None, speakers) is None  # 원래대로
    assert read_parts([{"speaker": "화자3", "text": None}], speakers) == (Part("화자3"),)
    # 줄바꿈이 남으면 TXT의 한 줄이 깨진다. 빈 조각은 버리되 모두 비었으면 지운 줄이다
    assert read_parts([{"speaker": "화자1", "text": " 네\n 맞아요 "}, {"speaker": "화자2", "text": " "}], speakers) == (Part("화자1", "네 맞아요"),)
    assert read_parts([{"speaker": "화자 미상", "text": ""}], speakers) == (Part("화자 미상", ""),)


@pytest.mark.parametrize("parts", [
    [], {}, "x", [1], [{"speaker": "화자1"}, {"speaker": "화자2"}], [{"speaker": "아무개", "text": "네"}],
    [{"speaker": "화자1", "text": 3}], [{"text": "네"}], [{"speaker": "화자1", "text": "네"}] * 51,
])
def test_bad_parts_are_refused(parts):
    with pytest.raises(ValueError):
        read_parts(parts, ["화자1"])
