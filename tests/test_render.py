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
