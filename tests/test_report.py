"""변환 보고서: 여러 녹음을 변환하면 걸린 시간, 확인할 곳, 할 일을 한 파일에 모은다 (대화는 지어냈다)."""

import datetime
import html
import re
import urllib.parse
from pathlib import Path

import pytest

from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.render import render_txt, replace_names
from wav2txt.report import Recording, Report

CALL = [
    ("화자1", "안녕하세요. 푸른가구 고객센터입니다. 무엇을 도와드릴까요?"),
    ("화자2", "의자 3개를 샀는데 색이 달라요."),
    ("화자1", "확인해 드리겠습니다."),
    ("화자2", "네."),
]
SUMMARY = "[문의 내용]\n의자 색이 다르다고 함\n\n[안내한 내용]\n- 색을 확인함\n\n[상담원이 할 일]\n- 오늘 전화하기로 함\n\n[고객이 할 일]\n- 사진을 보내기로 함\n- 상자를 버리지 않기로 함"


def converted(rows=CALL, unsure=(), seconds=300.0, **timings):
    """10초에 한 줄씩 말한 결과. unsure에 든 단어는 모델이 자신 없어 한 것이다."""
    lines = []
    for i, (who, text) in enumerate(rows):
        words = tuple(Word(t, i * 10 + k, i * 10 + k + 0.9, 0.2 if t in unsure else 0.9) for k, t in enumerate(text.split()))
        lines.append(Utterance(who, words[0].start, words[-1].end, text, words))
    words = [w for u in lines for w in u.words]
    return Result(lines, words, [Turn(u.start, u.end, u.speaker) for u in lines], seconds, timings or {"transcribe": 4.0, "diarize": 5.0})


def recording(folder, name="의자 문의", result=None, summary=SUMMARY, **more):
    """대본과 요약까지 저장한 녹음 하나."""
    source, transcript = folder / "녹음" / f"{name}.wav", folder / "대본" / f"{name}.txt"
    result = result or converted()
    lines = replace_names(result.utterances, result.roles)
    for path, text in ((source, "소리"), (transcript, render_txt(lines)), (transcript.with_suffix(".요약.txt"), summary)):
        path.parent.mkdir(exist_ok=True)
        if text:
            path.write_text(text, encoding="utf-8")
    more = {"took": 10.0, "summary_took": 6.0 if summary else 0.0} | more
    made = Recording.converted(source, transcript, result, lines, **more)
    if summary:
        made.add_summary(summary, transcript.with_suffix(".요약.txt"), render_txt(lines))
    return made


def report(folder, *recordings, **more):
    more = {"total_seconds": 40.0} | more
    return Report(folder / "대본" / "변환 보고서.html", list(recordings), **more)


def text_of(page):
    """화면에 보이는 글. 태그와 스타일, 스크립트를 뺀다."""
    page = re.sub(r"<(style|script)\b.*?</\1>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def test_first_model_load_is_not_part_of_the_time_taken(tmp_path):
    first = recording(tmp_path, result=converted(load_asr=4.0, load_diarization=1.5, transcribe=4.0, diarize=5.0), took=15.5, summary_took=9.5, summary_load=3.5)
    second = recording(tmp_path, "책상 문의")
    made = report(tmp_path, first, second, total_seconds=42.0)
    assert (made.load, made.summary_load, made.taken) == (5.5, 3.5, 33.0)
    assert [r.seconds_taken for r in made.recordings] == [16.0, 16.0]  # 변환 10초 + 요약 6초
    page = text_of(made.html())
    assert "33 초" in page and "처음 모델 불러오기" in page and "5.5 초" in page and "3.5 초" in page
    assert "18배 빠름" in page  # 음성 600초 / 33초


def test_work_for_the_desk_is_counted_apart_from_the_customers(tmp_path):
    made = report(tmp_path, recording(tmp_path), recording(tmp_path, "문의 2", summary=SUMMARY.replace("- 오늘 전화하기로 함", "- 없음")))
    page = text_of(made.html())
    assert re.search(r"상담원이 할 일 1 건 .*고객이 할 일 4건", page)
    assert "사진을 보내기로 함" in page and "오늘 전화하기로 함" in page


def test_a_meeting_has_one_list_of_things_to_do(tmp_path):
    rows = [("화자1", "안건을 봅시다."), ("화자2", "예산부터 볼까요?"), ("화자1", "좋습니다. 제가 정리하겠습니다.")]
    page = text_of(report(tmp_path, recording(tmp_path, "주간 회의", converted(rows), "[한눈에 보기]\n예산 회의\n\n[결정과 할 일]\n- 예산을 정리하기로 함")).html())
    assert "결정과 할 일 1 건" in page and "상담원이 할 일" not in page


def test_without_summaries_nothing_is_said_about_things_to_do(tmp_path):
    page = text_of(report(tmp_path, recording(tmp_path, summary="")).html())
    assert "할 일" not in page and "요약" not in page


def test_places_to_check_open_the_recording_a_second_early(tmp_path):
    made = report(tmp_path, recording(tmp_path, "의자 #1 100%", converted(unsure=("3개를",))), recording(tmp_path, "책상"))
    page = made.html()
    assert made.places == 1 and [bool(r.checks) for r in made.recordings] == [True, False]
    link = urllib.parse.quote("../녹음/의자 #1 100%.wav") + "#t=10"  # 11초에 말했다
    assert f'href="{link}"' in page and "0:11" in page and "자신 없는 숫자" in text_of(page)


def test_kinds_of_checks_are_counted_on_the_first_tile(tmp_path):
    made = report(tmp_path, recording(tmp_path, result=converted(unsure=("3개를",))), recording(tmp_path, "나", converted(CALL[:1])))
    assert 'data-v="2곳" data-l="자신 없는 숫자:1곳:warm|화자 1명:1곳:warm"' in made.html()


def test_every_link_leads_to_a_saved_file(tmp_path):
    made = report(tmp_path, recording(tmp_path, "50% 할인 & 'A/S'".replace("/", "∕"), converted(unsure=("3개를", "색이"))), recording(tmp_path, "나"))
    links = [html.unescape(x) for x in re.findall(r'<a [^>]*href="([^"]+)"', made.html())]
    assert len(links) >= 6
    for link in links:
        assert (made.path.parent / urllib.parse.unquote(link.partition("#")[0])).is_file(), link


def test_unsure_words_and_overlaps_are_listed_without_asking_for_a_check(tmp_path):
    result = converted(unsure=("색이",))
    result.utterances[2] = Utterance(**{**vars(result.utterances[2]), "overlap": ("화자2",)})
    made = report(tmp_path, recording(tmp_path, result=result))
    page = text_of(made.html())
    assert made.places == 0 and "자신 없는 말 1" in page and "색이" in page and "말이 겹친 곳 1" in page


def test_text_from_recordings_is_never_read_as_markup(tmp_path):
    rows = [*CALL, ("화자2", "<img src=x onerror=alert(1)> {{items}}")]
    name = "<b>굵게</b> \"따옴표\"".replace("/", "∕")
    page = report(tmp_path, recording(tmp_path, name, converted(rows, unsure=("<img",)), "[문의 내용]\n<script>alert(1)</script> {{kpi}}")).html()
    assert "<img" not in page and "<script>alert" not in page and "<b>굵게" not in page
    assert "{{kpi}}" in text_of(page)  # 말에 틀의 표시와 같은 글이 있어도 그대로 보인다


def test_the_page_needs_nothing_from_outside(tmp_path):
    page = report(tmp_path, recording(tmp_path)).html()
    assert not re.search(r"https?://|@import|url\(", page) and "{{" not in page


def test_failures_are_shown_first_of_all(tmp_path):
    failed = Recording(tmp_path / "녹음" / "깨진 파일.wav", error="읽을 수 없는 오디오 파일입니다", took=0.1)
    unsummarized = recording(tmp_path, summary="", summary_error="Ollama 오류: out of memory")
    made = report(tmp_path, unsummarized, failed, total_seconds=20.0)
    page = text_of(made.html())
    assert "1 / 2개" in page and "실패 1" in page
    assert "변환 실패 읽을 수 없는 오디오 파일입니다" in page and "요약 실패 Ollama 오류: out of memory" in page
    assert report(tmp_path, failed).html()  # 모두 실패해도 까닭을 볼 수 있다


def test_a_summary_cut_short_is_flagged(tmp_path):
    from wav2txt.summary import CUT_NOTE

    assert [c.title for c in recording(tmp_path, summary=f"{SUMMARY}\n{CUT_NOTE}").checks] == ["요약이 중간에 멈춤"]


@pytest.mark.parametrize("seconds, shown", [(59.6, "1분"), (3725, "1시간 2분 5초"), (0.4, "0.4초")])
def test_times_are_written_in_words(seconds, shown):
    from wav2txt.report import spoken_time

    assert spoken_time(seconds) == shown


def test_report_says_when_and_from_where(tmp_path):
    made = report(tmp_path, recording(tmp_path), made=datetime.date(2026, 3, 2), notes=[("장치 가짜 GPU", "이 컴퓨터에서 변환했습니다.")])
    page = text_of(made.html())
    assert "녹음 · 2026년 3월 2일" in page and "장치 가짜 GPU" in page
    made.write()
    assert made.path.read_text(encoding="utf-8") == made.html()


def test_a_file_name_that_is_not_utf8_does_not_stop_the_report(tmp_path):
    # 리눅스에서 EUC-KR로 적힌 이름은 파이썬이 짝 없는 대리 문자로 읽는다. 모두 변환한 뒤에 보고서에서 멈추면 안 된다
    name = "회의".encode("euc-kr").decode("utf-8", "surrogateescape")
    made = Report(tmp_path / "변환 보고서.html", [Recording(tmp_path / f"{name}.wav", error=f"{name}을 읽지 못함", took=0.1)], 1.0)
    made.write()
    assert "%C8%B8%C0%C7.wav" in made.path.read_text(encoding="utf-8")  # 링크는 디스크의 이름 그대로


def test_both_hearings_are_shown_side_by_side(tmp_path):
    result = converted(unsure=("3개를", "색이", "확인해"), transcribe=4.0, diarize=5.0, again=1.5)
    result.second = {11.0: "4개를", 13.0: ""}  # '확인해'는 두 번 같게 들렸다
    made = report(tmp_path, recording(tmp_path, result=result))
    page = made.html()
    assert made.places == 2
    assert "0:11 3개를 또는 4개를" in text_of(page) and "0:13 색이 또는 말 없음" in text_of(page)
    assert "의자 3개를 샀는데 색이 달라요." in page  # 앞뒤에 이어진 말은 풀이말에
    assert "자신 없는 말 1" in text_of(page)
    assert "받아쓰기 5.5 초" in text_of(page) and "다시 듣기 1.5초 포함" in text_of(page)


def test_a_long_piece_of_speech_without_words_is_cut_short(tmp_path):
    result = converted()
    result.turns.append(Turn(100, 130, "화자2"))
    result.second = {100: "여보세요 " * 30}
    page = text_of(report(tmp_path, recording(tmp_path, result=result)).html())
    assert "여보세요 여보세요" in page and "여보세요 " * 12 not in page


def test_a_saved_report_gives_its_recordings_back(tmp_path):
    result = converted(unsure=("3개를", "색이"), load_asr=2.0, transcribe=4.0, diarize=5.0)
    result.second = {11.0: "</script>4개를"}
    result.utterances[2] = Utterance(**{**vars(result.utterances[2]), "overlap": ("화자2",)})
    made = report(
        tmp_path, recording(tmp_path, "의자 #1", result=result), recording(tmp_path, "요약 없음", summary="", summary_error="Ollama 오류"),
        Recording(tmp_path / "녹음" / "깨진 파일.wav", error="읽을 수 없음", took=0.1), planned=5,
    )
    made.write()
    saved = Report.saved(made.path)
    assert saved.unfinished and saved.recordings == made.recordings
    assert [r.checks for r in saved.recordings] == [r.checks for r in made.recordings]


def test_a_moved_folder_still_gives_its_recordings_back(tmp_path):
    here = tmp_path / "여기"
    here.mkdir()
    made = report(here, recording(here))
    made.write()
    there = here.rename(tmp_path / "저기")
    [again] = Report.saved(there / "대본" / made.path.name).recordings
    assert again.source.resolve() == (there / "녹음" / "의자 문의.wav").resolve() and again.summary == SUMMARY


@pytest.mark.parametrize("text", ["", "<html>앞선 판의 보고서</html>", '<script type="application/json" id="saved">{"version": 1, "recordings": [{}]}</script>',
                                  '<script type="application/json" id="saved">{</script>'])
def test_a_report_without_usable_data_is_as_good_as_none(tmp_path, text):
    path = tmp_path / "변환 보고서.html"
    assert Report.saved(path) is None
    path.write_text(text, encoding="utf-8")
    assert Report.saved(path) is None


def test_an_unfinished_report_says_how_far_it_got(tmp_path):
    page = text_of(report(tmp_path, recording(tmp_path), planned=3).html())
    assert "3개 가운데 1개까지" in page and "1 / 3개" in page
    assert "가운데" not in text_of(report(tmp_path, recording(tmp_path), planned=1).html())


def test_a_transcript_made_earlier_is_listed_without_guessing(tmp_path):
    kept = recording(tmp_path)
    earlier = Recording.from_transcript(kept.source, kept.transcript)
    made = report(tmp_path, earlier, recording(tmp_path, "책상 문의"))
    page = text_of(made.html())
    assert (earlier.lines, earlier.speakers, earlier.places) == (4, 2, 0)
    assert "전에 만든 대본" in page and "2 / 2개" in page
    assert "음성 5분" in page and "음성 10분" not in page  # 길이를 모르는 녹음은 속도에 넣지 않는다


def test_models_loaded_in_two_runs_are_counted_twice(tmp_path):
    rows = [recording(tmp_path, name, converted(load_asr=2.0, transcribe=4.0, diarize=5.0), took=12.0) for name in ("가", "나")]
    page = text_of(report(tmp_path, *rows).html())
    assert "받아쓰기 · 화자 분리 4초 2번" in re.sub(r"(\d) 초", r"\1초", page)
