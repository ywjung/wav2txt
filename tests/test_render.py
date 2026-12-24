from wav2txt.models import Utterance
from wav2txt.render import format_time, render_txt


def test_format_time():
    assert format_time(0) == "00:00:00"
    assert format_time(65.9) == "00:01:05"
    assert format_time(3725.2) == "01:02:05"
    assert format_time(-1) == "00:00:00"


def test_render_txt_lines():
    text = render_txt([Utterance("화자1", 1.2, 5.8, "안녕하세요"), Utterance("화자2", 5.8, 9.0, "네")])
    assert text == "[00:00:01 - 00:00:05] 화자1: 안녕하세요\n[00:00:05 - 00:00:09] 화자2: 네\n"


def test_render_empty():
    assert render_txt([]) == ""


def test_overlap_note_is_appended():
    text = render_txt([Utterance("화자1", 0.0, 5.0, "안녕하세요", overlap=("화자2", "화자3"))])
    assert text == "[00:00:00 - 00:00:05] 화자1: 안녕하세요 (동시 발화: 화자2, 화자3)\n"


def test_name_speakers_in_first_speaking_order():
    from wav2txt.render import name_speakers

    utts = [
        Utterance("화자1", 0.0, 1.0, "안녕하십니까", overlap=("화자2",)),
        Utterance("화자2", 1.0, 2.0, "네"),
        Utterance("화자3", 2.0, 3.0, "여보세요"),
    ]
    named = name_speakers(utts, ["상담원", "고객"])
    assert [(u.speaker, u.overlap) for u in named] == [("상담원", ("고객",)), ("고객", ()), ("화자3", ())]
    merged = name_speakers(utts[:2], ["고객", "고객"])  # 같은 이름이면 한 줄로
    assert len(merged) == 1 and merged[0].text == "안녕하십니까 네" and merged[0].end == 2.0


def test_lines_split_on_purpose_stay_split_after_naming():
    from wav2txt.render import name_speakers

    utts = [Utterance("화자1", 0.0, 1.0, "앞말"), Utterance("화자1", 30.0, 31.0, "한참 뒤")]
    assert [(u.speaker, u.text) for u in name_speakers(utts, ["강사"])] == [("강사", "앞말"), ("강사", "한참 뒤")]


def test_blank_name_keeps_the_speaker_number():
    from wav2txt.render import name_speakers

    utts = [Utterance("화자1", 0.0, 1.0, "가"), Utterance("화자2", 1.0, 2.0, "나")]
    assert [u.speaker for u in name_speakers(utts, ["", "고객"])] == ["화자1", "고객"]
