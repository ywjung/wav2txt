"""화면(index.html)을 실제 브라우저로 눌러 보는 테스트. 대화는 모두 지어낸 것이다.

설치된 Chrome을 쓴다(없으면 playwright가 받아 둔 Chromium). 둘 다 없으면 건너뛴다.
WAV2TXT_TEST_BROWSER=webkit(Safari의 엔진)이나 firefox로 다른 브라우저에서도 돌린다. 먼저 `playwright install webkit`으로 받아야 한다.
"""

import io
import os
import sys
import threading
import time
import zipfile
from dataclasses import replace
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.kept import ResultStore
from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.summary import Summarizer
from wav2txt.terms import TermsStore
from wav2txt.ui.server import App, make_handler

sync_api = pytest.importorskip("playwright.sync_api", reason="화면 테스트에는 playwright가 필요합니다 (uv sync)")
expect = sync_api.expect
CHOSEN = os.environ.get("WAV2TXT_TEST_BROWSER")  # chrome | webkit | firefox. 골라서 돌릴 때는 없으면 건너뛰지 않고 실패한다
BROWSER = CHOSEN or "chrome"
MAC = sys.platform == "darwin"
WHOLE = 0.99  # 화면에 다 보인다. WebKit은 다 보이는 줄도 소수점 자리 때문에 0.9996으로 센다

CALL = [
    ("화자1", "안녕하세요. 푸른가구 고객센터입니다. 무엇을 도와드릴까요?"),
    ("화자2", "의자 색이 다르게 왔어요."),
    ("화자1", "확인해 드리겠습니다. 성함이 어떻게 되세요?"),
    ("화자2", "박하늘이요."),
    ("화자1", "네,"),
    ("화자2", "잠시만 기다려 주세요."),
]


def spoken(rows):
    """한 줄에 2초씩, 단어마다 시간을 붙인 발화들."""
    lines = []
    for i, (who, text) in enumerate(rows):
        texts = text.split()
        step = 1.8 / len(texts)
        words = tuple(Word(t, round(i * 2 + k * step, 3), round(i * 2 + (k + 1) * step, 3)) for k, t in enumerate(texts))
        lines.append(Utterance(who, words[0].start, words[-1].end, text, words))
    return lines


class FakePipeline:
    def __init__(self, rows=CALL):
        self.rows, self.gate, self.sure = rows, None, {}  # sure: 단어마다 모델의 확신도

    def load(self, progress=None):
        return {}

    def run(self, audio, options, progress=lambda s: None):
        while self.gate is not None and not self.gate.wait(0.02):
            progress("화자 분리 중 · 목소리 특징 추출 40%")
        lines = [replace(u, words=tuple(replace(w, confidence=self.sure.get(w.text)) for w in u.words)) for u in spoken(self.rows)]
        return Result(
            lines, [w for u in lines for w in u.words], [Turn(u.start, u.end, u.speaker) for u in lines], len(audio) / 16000,
            {"transcribe": 0.5, "diarize": 0.5},
        )

    def transcribe_chunk(self, audio, options):
        return [Word("회의를", 0.1, 0.4), Word("시작하겠습니다.", 0.4, 0.8)]

    def attribute(self, audio, words, options, progress=lambda s: None, timings=None):
        return self.run(audio, options, progress)


def wav(seconds=12.0):
    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, (np.sin(np.arange(int(seconds * 16000)) / 20) * 8000).astype(np.int16))
    return buffer.getvalue()


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    # 마이크 대신 1.2초 소리와 1초 쉼이 되풀이되는 파일을 듣는다
    voice = tmp_path_factory.mktemp("mic") / "voice.wav"
    loud = np.sin(np.arange(int(1.2 * 16000)) / 20) * 8000
    wavfile.write(voice, 16000, np.concatenate([loud, np.zeros(16000)]).astype(np.int16))
    args = [
        "--autoplay-policy=no-user-gesture-required", "--mute-audio",
        "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", f"--use-file-for-fake-audio-capture={voice}",
    ]
    with sync_api.sync_playwright() as p:
        if BROWSER != "chrome":
            prefs = {"firefox_user_prefs": {"media.autoplay.default": 0, "media.volume_scale": "0"}} if BROWSER == "firefox" else {}
            opened = getattr(p, BROWSER).launch(**prefs)
            yield opened
            opened.close()
            return
        for options in ({"channel": "chrome"}, {}):
            try:
                opened = p.chromium.launch(args=args, **options)
                break
            except sync_api.Error:
                continue
        else:
            (pytest.fail if CHOSEN else pytest.skip)("화면 테스트에 쓸 Chrome이나 Chromium이 없습니다")
        yield opened
        opened.close()


@pytest.fixture
def ui(browser, tmp_path, ollama):
    """가짜 변환기와 가짜 Ollama를 붙인 서버와, 그 화면을 연 탭."""
    terms = tmp_path / "terms.txt"
    terms.write_text("의자색 = 의자 색\n", encoding="utf-8")
    pipeline = FakePipeline()
    app = App(pipeline, {"device": "cpu", "model_dir": "/x", "models": {}}, terms=TermsStore(terms), summarizer=Summarizer(ollama.url))
    app.preload()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    context = browser.new_context(accept_downloads=True)
    page = context.new_page()
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{httpd.server_port}/")
    yield SimpleNamespace(page=page, app=app, pipeline=pipeline, terms=terms, ollama=ollama, context=context)
    context.close()
    httpd.shutdown()
    httpd.server_close()
    assert errors == []


def open_setup(page):
    """결과를 보는 동안 접어 둔 설정을 연다."""
    if not page.locator("#run").is_visible():
        page.click("#setupToggle")


def convert(page, name="통화.wav", seconds=12.0):
    page.set_input_files("#file", {"name": name, "mimeType": "audio/wav", "buffer": wav(seconds)})
    open_setup(page)
    page.click("#run")
    expect(page.locator("#result")).to_be_visible()
    expect(page.locator("#progress")).to_be_hidden()


def rename(page, old, new):
    page.locator("#legend button", has_text=old).click()
    page.locator("#legend input").fill(new)
    page.locator("#legend input").press("Enter")


def shows_names(page, *names):
    expect(page.locator("#legend .spk")).to_have_text(list(names))


def txt(page):
    """저장될 TXT의 줄들. 시각은 뺀다."""
    return [line.split("] ", 1)[1] for line in page.locator("#txtPreview").text_content().splitlines()]


def saves(page, *lines):
    """저장될 TXT가 이 줄들이 되기를 기다린다."""
    until = time.monotonic() + 5
    while txt(page) != list(lines) and time.monotonic() < until:
        page.wait_for_timeout(20)
    assert txt(page) == list(lines)


def test_a_call_is_shown_with_roles(ui):
    convert(ui.page)
    shows_names(ui.page, "상담원", "고객")
    expect(ui.page.locator("#rolesHint")).to_be_visible()
    assert txt(ui.page)[1] == "고객: 의자색이 다르게 왔어요."  # 사전이 '의자 색'을 고쳤다


def test_typed_names_win_and_a_cleared_name_goes_back(ui):
    convert(ui.page)
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    rename(ui.page, "상담원", "")
    shows_names(ui.page, "화자1", "박 선생님")
    expect(ui.page.locator("#rolesHint")).to_be_hidden()


def test_role_names_follow_the_dictionary_switch_but_typed_names_stay(ui):
    # 사전이 고쳐야 고객센터 통화로 보이는 대본
    ui.pipeline.rows = [("화자1", "안녕하세요. 푸른가구 고갱센터입니다."), *CALL[1:]]
    ui.terms.write_text("고객센터 = 고갱센터\n", encoding="utf-8")
    convert(ui.page)
    shows_names(ui.page, "상담원", "고객")
    open_setup(ui.page)
    ui.page.uncheck("#useTerms")
    shows_names(ui.page, "화자1", "화자2")
    expect(ui.page.locator("#rolesHint")).to_be_hidden()
    rename(ui.page, "화자2", "박 선생님")
    shows_names(ui.page, "화자1", "박 선생님")
    ui.page.check("#useTerms")
    shows_names(ui.page, "상담원", "박 선생님")


def test_same_name_joins_lines_in_the_txt(ui):
    convert(ui.page)
    rename(ui.page, "고객", "상담원")
    joined = " ".join(text for _, text in CALL).replace("의자 색", "의자색")
    saves(ui.page, f"상담원: {joined}")
    assert ui.page.locator("#transcript .utt").count() == len(CALL)  # 화면의 줄은 그대로 둔다


def test_clicking_a_word_plays_from_it(ui):
    convert(ui.page)
    ui.page.locator("#transcript .w", has_text="성함이").click()
    ui.page.wait_for_function("document.getElementById('audio').currentTime >= 4")
    ui.page.wait_for_function("document.querySelector('#transcript .utt.current')?.textContent.includes('성함이')")


def saved_as(download):
    """받은 파일의 이름. Linux용 WebKit은 빈칸을 _로 바꾼다(다른 브라우저는 화면이 정한 이름 그대로 저장한다)."""
    name = download.suggested_filename
    return name.replace("_", " ") if BROWSER == "webkit" and not MAC else name


def test_download_has_the_names_on_the_screen(ui):
    convert(ui.page, "3월 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    with ui.page.expect_download() as info:
        ui.page.click("#download")
    assert saved_as(info.value) == "3월 통화.txt"
    assert "] 박 선생님: 박하늘이요.\n" in open(info.value.path(), encoding="utf-8").read()


def test_a_new_conversion_forgets_old_names(ui):
    convert(ui.page)
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    ui.pipeline.rows = CALL[1:4]
    open_setup(ui.page)
    ui.page.click("#run")
    expect(ui.page.locator("#transcript .utt")).to_have_count(3)
    shows_names(ui.page, "화자2", "화자1")


# ---------------------------------------------------------------- 배치


def test_the_transcript_fills_the_first_screen_and_the_settings_fold_away(ui):
    ui.page.set_viewport_size({"width": 1440, "height": 900})
    expect(ui.page.locator("#setupToggle")).to_be_hidden()  # 시작할 때는 설정이 화면이다
    convert(ui.page)
    expect(ui.page.locator("#setup")).to_be_hidden()
    for i in range(len(CALL)):
        expect(row(ui.page, i)).to_be_in_viewport(ratio=WHOLE)
    ui.page.click("#setupToggle")
    expect(ui.page.locator("#run")).to_be_in_viewport(ratio=WHOLE)
    expect(row(ui.page, 0)).to_be_in_viewport(ratio=WHOLE)  # 설정을 열어도 대본은 그대로 보인다
    ui.page.click("#setupToggle")
    expect(ui.page.locator("#setup")).to_be_hidden()


def test_the_player_stays_in_sight_on_a_phone(ui):
    ui.page.set_viewport_size({"width": 375, "height": 812})
    ui.pipeline.rows = CALL * 8
    convert(ui.page)
    row(ui.page, len(CALL) * 8 - 1).scroll_into_view_if_needed()
    expect(ui.page.locator("#play")).to_be_in_viewport(ratio=WHOLE)
    assert ui.page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    # 재생하는 줄로 돌아갈 때 위에 붙은 재생 칸이 그 줄을 가리지 않는다
    ui.page.evaluate("document.getElementById('audio').currentTime = 5")
    ui.page.wait_for_function("""() => {
        const line = document.querySelector('#transcript .utt.current'), player = document.querySelector('.player');
        return line && line.getBoundingClientRect().top >= player.getBoundingClientRect().bottom && line.getBoundingClientRect().bottom <= innerHeight;
    }""")


def test_each_name_sits_beside_its_own_bars(ui):
    convert(ui.page)
    rename(ui.page, "고객", "상담원")  # 이름이 같아도 줄은 나뉘어 있어 다시 따로 이름을 줄 수 있다
    shows_names(ui.page, "상담원", "상담원")
    middles = "els => els.map(e => { const b = e.getBoundingClientRect(); return Math.round(b.top + b.height / 2); })"
    names = ui.page.locator("#legend .spk").evaluate_all(middles)
    assert names == ui.page.locator("#timeline .track").evaluate_all(middles)


def test_the_saved_txt_can_be_read_in_place(ui):
    convert(ui.page)
    ui.page.get_by_role("button", name="TXT", exact=True).click()
    expect(ui.page.locator("#txtPreview")).to_be_visible()
    expect(ui.page.locator("#transcript")).to_be_hidden()
    ui.page.get_by_role("button", name="대본", exact=True).click()
    expect(ui.page.locator("#transcript")).to_be_visible()


@pytest.mark.parametrize("width", [375, 1440])
def test_the_usage_card_opens_inside_the_window(ui, width):
    ui.page.set_viewport_size({"width": width, "height": 900})
    convert(ui.page)
    ui.page.get_by_text("사용법", exact=True).click()
    expect(ui.page.locator("#usage dl")).to_be_in_viewport(ratio=WHOLE)
    ui.page.keyboard.press("Escape")
    expect(ui.page.locator("#usage dl")).to_be_hidden()


def test_explanations_open_from_the_keyboard(ui):
    ui.page.get_by_role("button", name="화자 수 고르는 방법").focus()
    tip = ui.page.get_by_role("tooltip")
    expect(tip).to_contain_text("1분 이하의 짧은 녹음")
    ui.page.keyboard.press("Escape")
    expect(tip).to_be_hidden()


def split_again(page, count):
    page.locator("#resplit summary").click()
    page.locator("#resplitCount").fill(str(count))
    page.locator("#resplitCount").press("Enter")


def test_a_short_recording_counted_automatically_asks_to_check_the_speakers(ui):
    convert(ui.page)
    chip = ui.page.locator("#resplit summary")
    expect(chip).to_have_text("화자 수 확인")
    chip.click()
    expect(ui.page.locator("#resplitCount")).to_be_focused()
    expect(ui.page.locator("#resplitCount")).to_have_value("2")
    ui.page.keyboard.press("Escape")
    expect(ui.page.locator("#resplitCount")).to_be_hidden()
    ui.pipeline.rows = [("화자1", text) for _, text in CALL]
    split_again(ui.page, 1)
    expect(ui.page.locator("#stats")).to_contain_text("화자1명")
    expect(ui.page.locator("#status")).to_contain_text("다시 나눴습니다")
    expect(chip).to_have_text("다시 나누기")  # 사람 수를 정했으니 더 묻지 않는다
    convert(ui.page, "긴 통화.wav", seconds=61)
    expect(chip).to_have_text("다시 나누기")


def test_splitting_speakers_again_asks_before_dropping_fixed_lines(ui):
    convert(ui.page)
    rename(ui.page, "고객", "박 선생님")
    retype(ui.page, 3, "박하늘입니다.")
    shows_line(ui.page, 3, "박 선생님", "박하늘입니다.")
    said, answers = [], [False, True]
    ui.page.on("dialog", lambda d: (said.append(d.message), d.accept() if answers.pop(0) else d.dismiss()))
    with ui.page.expect_event("dialog"):
        split_again(ui.page, 2)
    shows_line(ui.page, 3, "박 선생님", "박하늘입니다.")
    assert len(said) == 1 and "고친 줄 1개" in said[0]
    ui.page.keyboard.press("Escape")
    split_again(ui.page, 2)
    shows_line(ui.page, 3, "박 선생님", "박하늘이요.")  # 정한 이름은 남고, 고친 줄은 받아쓴 그대로 돌아갔다
    ui.page.wait_for_function("document.getElementById('audio').duration === 12")


def test_a_split_that_fails_or_is_stopped_leaves_the_transcript(ui):
    convert(ui.page)
    before = txt(ui.page)
    ui.pipeline.gate = threading.Event()
    split_again(ui.page, 3)
    expect(ui.page.locator("#progTitle")).to_have_text("화자 다시 나누는 중")
    ui.page.click("#progStop")
    expect(ui.page.locator("#progress")).to_be_hidden()
    expect(ui.page.locator("#status")).to_contain_text("전 결과 그대로")
    assert txt(ui.page) == before
    ui.pipeline.gate = None
    ui.app.file_audio_kept.clear()
    split_again(ui.page, 3)
    expect(ui.page.locator("#status.err")).to_contain_text("다시 변환해 주세요")
    assert txt(ui.page) == before


def test_without_the_sound_there_is_nothing_to_split_again(ui):
    convert(ui.page, seconds=61)
    expect(ui.page.locator("#resplit")).to_be_visible()
    ui.app.file_audio_kept.clear()
    ui.page.reload()
    expect(ui.page.locator("#result")).to_be_visible()
    expect(ui.page.locator("#resplit")).to_be_hidden()


@pytest.mark.parametrize("width", [320, 375, 820, 1440])
def test_the_speaker_count_card_opens_inside_the_window(ui, width):
    ui.page.set_viewport_size({"width": width, "height": 800})
    convert(ui.page, "아주 긴 이름의 2026년 12월 26일 오후 정기 회의 녹음 파일 최종본(수정).wav")
    ui.page.locator("#resplit summary").click()
    expect(ui.page.locator("#resplit form")).to_be_in_viewport(ratio=WHOLE)
    assert ui.page.evaluate("document.documentElement.scrollWidth - innerWidth") == 0


def doubted(page):
    return page.locator("#transcript .w.doubt")


def underline(locator):
    return locator.evaluate("e => getComputedStyle(e).textDecorationLine")


def test_words_the_model_was_unsure_of_are_underlined(ui):
    ui.pipeline.sure = {"의자": 0.1, "색이": 0.1, "다르게": 0.41, "왔어요.": 0.6, "박하늘이요.": 0.2}  # 의자 색이: 용어 사전이 고친다
    convert(ui.page)
    expect(doubted(ui.page)).to_have_text(["다르게", "박하늘이요."])
    word = doubted(ui.page).first
    assert underline(word) == "underline" and "자신 없어" in word.get_attribute("data-tip")
    ui.page.get_by_role("switch", name="자신 없는 단어").click()
    assert underline(word) == "none" and "자신 없어" in word.get_attribute("data-tip")
    ui.page.reload()  # 끈 것은 다음에도 꺼져 있다
    expect(doubted(ui.page)).to_have_count(2)
    assert underline(doubted(ui.page).first) == "none"
    ui.page.get_by_role("switch", name="자신 없는 단어").click()
    assert underline(doubted(ui.page).first) == "underline"
    retype(ui.page, 3, "박하늘입니다.")  # 사람이 고친 줄은 더 묻지 않는다
    expect(doubted(ui.page)).to_have_text(["다르게"])


def test_results_without_confidence_do_not_offer_the_marks(ui):
    convert(ui.page)
    expect(ui.page.get_by_role("switch", name="따라가기")).to_be_visible()
    expect(ui.page.get_by_role("switch", name="자신 없는 단어")).to_be_hidden()


def test_a_number_the_transcript_does_not_have_is_flagged(ui):
    ui.ollama.parts = ["[상담원이 할 일]\n- 9시에 방문하기로 함"]
    convert(ui.page)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryText mark")).to_have_text("9")
    expect(ui.page.locator("#summaryNote")).to_contain_text("대본에 없는 숫자 1곳")
    ui.page.reload()
    expect(ui.page.locator("#summaryNote")).to_contain_text("대본에 없는 숫자 1곳")


def test_only_parts_with_something_to_do_stand_out(ui):
    # 상담원의 일과 고객의 일은 따로 보이고, 할 일이 없는 칸은 튀지 않는다. 전에 남긴 요약의 [남은 약속]도 그대로 보인다
    ui.ollama.parts = ["[안내한 내용]\n- 색을 확인함\n\n[상담원이 할 일]\n- 오늘 전화하기로 함\n\n[고객이 할 일]\n- 없음\n\n[남은 약속]\n- 사진을 보내기로 함"]
    convert(ui.page)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryText .sec.todo h3")).to_have_text(["상담원이 할 일", "남은 약속"])
    expect(ui.page.locator("#summaryText .sec h3")).to_have_count(4)


# ---------------------------------------------------------------- 재생


def now(page):
    return page.evaluate("document.getElementById('audio').currentTime")


def test_the_play_button_and_the_space_bar_play_and_pause(ui):
    convert(ui.page)
    ui.page.get_by_role("button", name="재생", exact=True).click()
    ui.page.wait_for_function("document.getElementById('audio').currentTime > 0.2")
    ui.page.get_by_role("button", name="일시정지").click()
    ui.page.wait_for_function("document.getElementById('audio').paused")
    ui.page.locator("#timeline").focus()
    ui.page.keyboard.press("Space")
    ui.page.wait_for_function("!document.getElementById('audio').paused")
    expect(ui.page.get_by_role("button", name="일시정지")).to_be_visible()


def test_the_timeline_moves_the_playback(ui):
    convert(ui.page)
    ui.page.wait_for_function("document.getElementById('audio').duration === 12")
    box = ui.page.locator("#timeline").bounding_box()
    ui.page.mouse.click(box["x"] + box["width"] * 0.755, box["y"] + 5)  # 9.06초. 딱 9초를 누르면 1픽셀 차이로 8초가 된다
    assert now(ui.page) == pytest.approx(9.06, abs=0.04)
    expect(ui.page.locator("#now")).to_have_text("00:09")
    slider = ui.page.get_by_role("slider", name="재생 위치")
    slider.press("ArrowLeft")
    assert now(ui.page) == pytest.approx(4, abs=0.1)
    expect(slider).to_have_attribute("aria-valuetext", "00:04")
    slider.press("End")
    assert now(ui.page) == pytest.approx(12, abs=0.1)


def test_speed_and_sound_can_be_changed(ui):
    convert(ui.page)
    ui.page.click("#speed")
    expect(ui.page.locator("#speed")).to_have_text("1.25배")
    ui.page.get_by_role("button", name="소리 끄기").click()
    assert ui.page.evaluate("[audio.playbackRate, audio.muted]") == [1.25, True]
    convert(ui.page)  # 다음 녹음도 고른 빠르기로 듣는다
    ui.page.wait_for_function("audio.duration === 12")
    assert ui.page.evaluate("audio.playbackRate") == 1.25


def test_a_recording_that_is_gone_cannot_be_played(ui):
    convert(ui.page)
    ui.app.file_audio_kept.clear()
    ui.page.reload()
    shows_names(ui.page, "상담원", "고객")
    expect(ui.page.locator("#play")).to_be_disabled()


@pytest.mark.parametrize("width", [1440, 375])
def test_a_sound_the_browser_cannot_open_says_so(ui, width):
    """aiff나 amr처럼 변환은 되지만 브라우저가 열지 못하는 녹음. 대본은 그대로 쓴다."""
    ui.page.set_viewport_size({"width": width, "height": 800})
    convert(ui.page)
    ui.page.route("**/api/jobs/*/recording.wav", lambda route: route.fulfill(body=b"x", content_type="audio/wav"))  # 어느 브라우저도 열지 못한다
    ui.page.reload()
    notice = ui.page.get_by_role("button", name="재생할 수 없음")
    expect(notice).to_be_in_viewport(ratio=WHOLE)
    expect(ui.page.locator("#play")).to_be_disabled()
    notice.click()
    expect(ui.page.locator("#tip")).to_contain_text("WAV")
    row(ui.page, 1).locator(".time").click()  # 대본을 눌러도 재생하려다 오류를 내지 않는다
    expect(ui.page.locator("#play")).to_have_attribute("aria-label", "재생")
    assert ui.page.evaluate("document.documentElement.scrollWidth - innerWidth") == 0
    convert(ui.page)  # 다음 녹음은 들을 수 있다
    expect(notice).to_be_hidden()
    expect(ui.page.locator("#play")).to_be_enabled()


@pytest.mark.parametrize("pressed", [False, True])
def test_a_sound_that_opens_on_the_second_try_can_be_played(ui, pressed):
    """Linux의 WebKit은 멀쩡한 녹음도 가끔 열지 못했다고 한다. 한 번 더 열어 보고, 그사이 누른 재생은 이어 간다."""
    convert(ui.page)
    if pressed:
        ui.page.click("#play")
    ui.page.evaluate("Object.defineProperty(audio, 'error', { configurable: true, value: { code: 4 } }); audio.dispatchEvent(new Event('error')); delete audio.error")
    expect(ui.page.get_by_role("button", name="재생할 수 없음")).to_be_hidden()
    if not pressed:
        ui.page.click("#play")
    ui.page.wait_for_function("!audio.paused && audio.currentTime > 0")
    expect(ui.page.locator("#play")).to_have_attribute("aria-label", "일시정지")


def test_a_computer_without_a_speaker_is_not_a_bad_recording(ui):
    """Firefox는 소리를 낼 장치가 없어도 error(3번)를 내고 소리 없이 계속 간다. 녹음 탓으로 돌리거나 재생을 막지 않는다."""
    convert(ui.page)
    ui.page.click("#play")
    ui.page.evaluate("Object.defineProperty(audio, 'error', { value: { code: 3 } }); audio.dispatchEvent(new Event('error'))")
    expect(ui.page.get_by_role("button", name="재생할 수 없음")).to_be_hidden()
    expect(ui.page.locator("#play")).to_be_enabled()
    expect(ui.page.locator("#play")).to_have_attribute("aria-label", "일시정지")


def test_the_play_button_does_not_stay_on_when_the_sound_turns_out_not_to_open(ui):
    """열지 못한다는 것을 알기 전에 눌렀을 때."""
    convert(ui.page)
    ui.page.click("#play")
    expect(ui.page.locator("#play")).to_have_attribute("aria-label", "일시정지")
    ui.page.evaluate("audio.src = URL.createObjectURL(new Blob(['x'])); audio.play().catch(() => {})")
    expect(ui.page.get_by_role("button", name="재생할 수 없음")).to_be_visible()
    expect(ui.page.locator("#play")).to_have_attribute("aria-label", "재생")


def test_stopping_right_after_starting_is_not_an_error(ui):
    convert(ui.page)
    ui.page.evaluate("for (let i = 0; i < 2; i++) document.getElementById('play').click()")
    ui.page.wait_for_timeout(300)
    expect(ui.page.get_by_role("button", name="재생할 수 없음")).to_be_hidden()
    expect(ui.page.locator("#play")).to_be_enabled()


def long_call(ui, lines=60):
    """한 화면에 다 들어가지 않는 대본을 띄운다. 0.4초마다 다음 줄로 넘어간다."""
    ui.pipeline.rows = [(f"화자{i % 2 + 1}", f"{i}번째 줄입니다.") for i in range(lines)]
    convert(ui.page, seconds=lines * 2)
    ui.page.evaluate("audio.playbackRate = audio.defaultPlaybackRate = 5")  # default: 화면이 녹음을 다시 열어도(load) 그대로


def sound_state(page):
    return page.evaluate("JSON.stringify({ code: audio.error?.code, message: audio.error?.message, ready: audio.readyState, network: audio.networkState, paused: audio.paused, at: audio.currentTime })")


def start_playing(page):
    try:
        page.click("#play")
    except sync_api.TimeoutError:
        pytest.fail("소리를 열지 못했습니다: " + sound_state(page))


def play_until(page, i):
    try:
        page.wait_for_function("i => [...document.querySelectorAll('#transcript .utt')].findIndex(u => u.matches('.current')) >= i", arg=i)
    except sync_api.TimeoutError:  # 재생이 시작되지 않는 일이 가끔 있다(Linux의 WebKit). 까닭을 남긴다
        pytest.fail("재생이 나아가지 않습니다: " + sound_state(page))


@pytest.mark.parametrize("width", [1440, 375])
def test_looking_elsewhere_while_playing_is_not_pulled_back(ui, width):
    ui.page.set_viewport_size({"width": width, "height": 800})
    long_call(ui)
    start_playing(ui.page)
    play_until(ui.page, 1)
    back = ui.page.get_by_role("button", name="지금 위치로")
    expect(back).to_be_hidden()
    ui.page.evaluate("document.querySelectorAll('#transcript .utt')[50].scrollIntoView({ block: 'center' })")
    expect(back).to_be_in_viewport(ratio=WHOLE)
    play_until(ui.page, 3)
    ui.page.wait_for_timeout(300)
    expect(row(ui.page, 50)).to_be_in_viewport(ratio=WHOLE)
    back.click()
    expect(back).to_be_hidden()
    expect(ui.page.locator("#transcript .utt.current")).to_be_in_viewport()
    play_until(ui.page, 8)
    expect(back).to_be_hidden()  # 다시 따라간다. 스스로 넘긴 것을 사용자가 넘긴 것으로 보지 않는다


def test_following_goes_on_when_the_playback_is_moved(ui):
    long_call(ui)
    start_playing(ui.page)
    play_until(ui.page, 1)
    ui.page.evaluate("document.querySelectorAll('#transcript .utt')[50].scrollIntoView({ block: 'center' })")
    back = ui.page.get_by_role("button", name="지금 위치로")
    expect(back).to_be_visible()
    row(ui.page, 50).locator(".time").click()
    expect(back).to_be_hidden()
    play_until(ui.page, 51)
    expect(ui.page.locator("#transcript .utt.current")).to_be_in_viewport()


@pytest.mark.parametrize(("width", "speakers"), [(375, 5), (820, 8), (1280, 8), (1280, 12)])
def test_every_speaker_is_on_the_timeline(ui, width, speakers):
    ui.page.set_viewport_size({"width": width, "height": 800})
    ui.pipeline.rows = [(f"화자{i + 1}", "안녕하세요.") for i in range(speakers)]
    convert(ui.page)
    expect(ui.page.locator("#legend .spk")).to_have_count(speakers)
    assert ui.page.evaluate("(e => e.scrollHeight - e.clientHeight)(document.querySelector('.timeline'))") == 0
    boxes = ui.page.locator("#legend .spk").evaluate_all("els => els.map(e => [e.getBoundingClientRect().top, e.getBoundingClientRect().bottom])")
    assert all(low <= top for (_, low), (top, _) in zip(boxes, boxes[1:]))  # 이름끼리 겹치지 않는다


@pytest.mark.parametrize("width", [320, 375, 768, 820, 1100])
def test_the_page_never_needs_sideways_scrolling(ui, width):
    ui.page.set_viewport_size({"width": width, "height": 800})
    convert(ui.page, "아주 긴 이름의 2026년 12월 26일 오후 정기 회의 녹음 파일 최종본(수정).wav")
    ui.page.locator("#recent summary").click()
    expect(ui.page.locator("#recentList .open")).to_be_in_viewport(ratio=WHOLE)
    expect(ui.page.locator("#recentList .del")).to_be_in_viewport(ratio=WHOLE)
    assert ui.page.evaluate("document.documentElement.scrollWidth - innerWidth") == 0


@pytest.mark.parametrize("wider", [0, 1.4] if MAC else [0])  # 1.4px: Linux의 한글 글꼴(Noto Sans CJK) 너비를 맥에서 흉내 낸다
def test_the_header_fits_whatever_it_says(ui, wider):
    """용어와 결과가 많고 상태 문구가 길어도 넘치지 않고, 단추 하나만 다음 줄로 밀리지 않는다."""
    convert(ui.page)
    if wider:
        ui.page.add_style_tag(content=f"header * {{ letter-spacing: {wider}px !important }}")
    two_rows, one_row = (360, 860) if MAC and not wider else (480, 1000)  # 이 너비부터 두 줄, 한 줄에 들어간다
    ui.page.evaluate("document.querySelector('#termsCount').textContent = ' 1234개'; document.querySelector('#recentCount').textContent = '20개'")
    rows = "new Set([...document.querySelectorAll('header > *')].filter(e => e.offsetWidth && e.className !== 'spacer').map(e => Math.round((e.getBoundingClientRect().top + e.getBoundingClientRect().bottom) / 24))).size"
    seen = {}
    for width in [*range(320, 1121, 20), 901, 931, 1001]:
        ui.page.set_viewport_size({"width": width, "height": 800})
        for pill in (["pill warn", '<span class="spinner"></span>모델 불러오는 중'], ["pill ok", "모델 준비됨"]):
            ui.page.evaluate("([c, t]) => { const p = document.querySelector('#modelPill'); p.className = c; p.innerHTML = t; }", pill)
            assert ui.page.evaluate("document.documentElement.scrollWidth - innerWidth") == 0, (width, pill)
        seen[width] = ui.page.evaluate(rows)
    assert [w for w, n in seen.items() if w >= two_rows and n > 2] == []
    assert [w for w, n in seen.items() if w >= one_row and n > 1] == []


# ---------------------------------------------------------------- 최근 결과와 여러 파일


def recent(page):
    """최근 결과 목록을 연다."""
    page.locator("#recent summary").click()
    return page.locator("#recentList .open")


def pick(page, *names, broken=()):
    page.set_input_files("#file", [
        {"name": n, "mimeType": "audio/wav", "buffer": b"not a sound" if n in broken else wav()} for n in names
    ])


def test_an_earlier_result_can_be_opened_again_with_its_fixes(ui):
    convert(ui.page, "첫째.wav")
    rename(ui.page, "고객", "박 선생님")
    retype(ui.page, 3, "박하늘입니다.")
    shows_line(ui.page, 3, "박 선생님", "박하늘입니다.")
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    ui.pipeline.rows = CALL[1:4]
    convert(ui.page, "둘째.wav")
    expect(ui.page.locator("#resultTitle")).to_have_text("둘째.wav")
    items = recent(ui.page)
    expect(items).to_have_count(2)
    expect(items.nth(0)).to_have_attribute("aria-current", "true")
    expect(items.nth(1)).to_contain_text("첫째.wav")
    expect(items.nth(1)).to_contain_text("고침")
    items.nth(1).click()
    expect(ui.page.locator("#resultTitle")).to_have_text("첫째.wav")
    expect(ui.page.locator("#recentList")).to_be_hidden()
    shows_names(ui.page, "상담원", "박 선생님")
    shows_line(ui.page, 3, "박 선생님", "박하늘입니다.")
    expect(ui.page.locator("#summaryText")).to_contain_text("납품은 금요일")
    ui.page.wait_for_function("audio.duration === 12")
    ui.page.reload()  # 새로 고치면 마지막에 보던 것이 나온다
    expect(ui.page.locator("#resultTitle")).to_have_text("첫째.wav")
    expect(ui.page.locator("#summaryText")).to_contain_text("납품은 금요일")


def test_results_are_still_there_after_the_tab_was_closed(ui):
    convert(ui.page, "3월 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    url = ui.page.url
    ui.page.close()
    page = ui.context.new_page()
    page.goto(url)
    expect(page.locator("#empty")).to_be_visible()  # 새 탭은 처음 화면에서 시작한다
    recent(page).first.click()
    shows_names(page, "상담원", "박 선생님")
    page.wait_for_function("document.getElementById('audio').duration === 12")


def test_a_conversion_goes_on_after_its_tab_was_closed(ui):
    ui.pipeline.gate = threading.Event()
    pick(ui.page, "통화.wav")
    ui.page.click("#run")
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    url = ui.page.url
    ui.page.close()
    page = ui.context.new_page()
    page.goto(url)
    expect(recent(page).first).to_contain_text("변환 중")
    page.locator("#recentList button").first.click()
    expect(page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.pipeline.gate.set()
    shows_names(page, "상담원", "고객")


def test_a_recording_without_speakers_can_be_opened_again(ui):
    record(ui.page)
    ui.pipeline.gate = threading.Event()
    ui.page.get_by_role("button", name="녹음 끝내기").click()
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.page.click("#progStop")
    expect(ui.page.locator("#liveTitle")).to_contain_text("화자 구분 없음")
    said = ui.page.locator("#liveLines .utt").count()
    ui.pipeline.gate = None
    convert(ui.page, "둘째.wav")
    item = recent(ui.page).nth(1)
    expect(item).to_contain_text("화자 구분 없음")
    item.click()
    expect(ui.page.locator("#liveLines .utt")).to_have_count(said)
    expect(ui.page.locator("#result")).to_be_hidden()
    recent(ui.page).first.click()
    expect(ui.page.locator("#resultTitle")).to_have_text("둘째.wav")


def test_the_first_screen_is_one_click_from_a_result(ui):
    home = ui.page.get_by_role("link", name="변환 화면")
    expect(home).to_be_hidden()  # 이미 첫 화면이다
    convert(ui.page, "첫째.wav")
    rename(ui.page, "고객", "박 선생님")
    retype(ui.page, 3, "박하늘입니다.", key=None)  # 적다가 만 줄도 저장하고 간다
    expect(home).to_have_attribute("href", "/")  # 새 탭으로 열어도 첫 화면이다
    home.click()
    expect(ui.page.locator("#empty")).to_be_visible()
    expect(ui.page.locator("#run")).to_be_visible()
    expect(ui.page.locator("#result")).to_be_hidden()
    expect(home).to_be_hidden()
    ui.page.reload()  # 새로 고쳐도 떠나온 결과로 끌려가지 않는다
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#empty")).to_be_visible()
    recent(ui.page).first.click()
    shows_names(ui.page, "상담원", "박 선생님")
    shows_line(ui.page, 3, "박 선생님", "박하늘입니다.")


def test_the_way_to_the_first_screen_waits_for_the_recording_to_end(ui):
    home = ui.page.get_by_role("link", name="변환 화면")
    record(ui.page)
    expect(home).to_be_hidden()  # 녹음은 이 화면에서만 끝낼 수 있다
    ui.pipeline.gate = threading.Event()
    ui.page.get_by_role("button", name="녹음 끝내기").click()
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.page.click("#progStop")
    expect(ui.page.locator("#liveTitle")).to_contain_text("화자 구분 없음")
    home.click()
    expect(ui.page.locator("#empty")).to_be_visible()
    expect(ui.page.locator("#live")).to_be_hidden()
    expect(recent(ui.page)).to_have_count(1)


def test_half_typed_words_are_saved_before_the_next_conversion(ui):
    convert(ui.page, "첫째.wav")
    retype(ui.page, 3, "박하늘입니다.", key=None)
    convert(ui.page, "둘째.wav")
    expect(ui.page.locator("#resultTitle")).to_have_text("둘째.wav")
    recent(ui.page).nth(1).click()
    shows_line(ui.page, 3, "고객", "박하늘입니다.")


def test_a_failed_conversion_leaves_the_result_on_the_screen(ui):
    convert(ui.page, "첫째.wav")
    open_setup(ui.page)
    pick(ui.page, "깨진.wav", broken=["깨진.wav"])
    ui.page.click("#run")
    expect(ui.page.locator("#status.err")).not_to_have_text("")
    expect(ui.page.locator("#resultTitle")).to_have_text("첫째.wav")
    ui.page.reload()
    expect(ui.page.locator("#resultTitle")).to_have_text("첫째.wav")


def test_the_dictionary_switch_holds_for_an_earlier_result(ui):
    convert(ui.page, "첫째.wav")
    shows_line(ui.page, 1, "고객", "의자색이 다르게 왔어요.")
    open_setup(ui.page)
    ui.page.uncheck("#useTerms")
    shows_line(ui.page, 1, "고객", "의자 색이 다르게 왔어요.")
    convert(ui.page, "둘째.wav")
    expect(ui.page.locator("#resultTitle")).to_have_text("둘째.wav")
    open_setup(ui.page)
    ui.page.check("#useTerms")
    shows_line(ui.page, 1, "고객", "의자색이 다르게 왔어요.")
    recent(ui.page).nth(1).click()
    expect(ui.page.locator("#resultTitle")).to_have_text("첫째.wav")
    shows_line(ui.page, 1, "고객", "의자색이 다르게 왔어요.")


def test_the_recent_list_forgets_what_the_server_forgot(ui):
    expect(ui.page.locator("#recent")).to_be_hidden()  # 변환한 것이 없으면 단추도 없다
    convert(ui.page, "첫째.wav")
    convert(ui.page, "둘째.wav")
    ui.app.jobs.popitem(last=False)
    expect(recent(ui.page)).to_have_count(1)
    ui.page.keyboard.press("Escape")
    expect(ui.page.locator("#recentList")).to_be_hidden()
    ui.app.jobs.clear()
    ui.page.reload()
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#recent")).to_be_hidden()


def keep_results(ui, tmp_path):
    """결과를 디스크에 남기는 서버로 바꾼다."""
    ui.app.results = ResultStore(tmp_path / "results")
    ui.page.reload()


def restart(ui):
    """서버를 껐다 켠 것처럼, 메모리에만 있던 것을 버린다."""
    for kept in (ui.app.jobs, ui.app.file_audio_kept, ui.app.live_audio_kept, ui.app.summaries):
        kept.clear()


def test_a_result_opens_after_the_server_was_restarted(ui, tmp_path):
    keep_results(ui, tmp_path)
    convert(ui.page, "3월 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    retype(ui.page, 3, "박하늘입니다.")
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    before = txt(ui.page)
    restart(ui)
    ui.page.reload()
    shows_names(ui.page, "상담원", "박 선생님")
    assert txt(ui.page) == before and "박 선생님: 박하늘입니다." in before
    expect(ui.page.locator("#summaryText")).to_contain_text("납품은 금요일")
    expect(ui.page.locator("#summaryNote")).not_to_contain_text("대본이 바뀌었습니다")
    expect(ui.page.locator("#status")).to_contain_text("녹음은 서버에 남아 있지 않아")
    expect(ui.page.locator("#play")).to_be_disabled()
    expect(recent(ui.page)).to_have_count(1)


def test_a_transcript_on_the_screen_can_be_fixed_after_a_restart(ui, tmp_path):
    keep_results(ui, tmp_path)
    convert(ui.page)
    ui.page.route("**/api/**", lambda route: route.abort())
    look_again(ui.page)
    expect(ui.page.locator("#modelPill")).to_have_text("서버 연결 안 됨")
    restart(ui)
    ui.page.unroute("**/api/**")
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    retype(ui.page, 3, "박하늘입니다.")
    expect(ui.page.locator("#status.err")).to_have_count(0)


def test_the_recent_list_says_how_long_results_stay(ui, tmp_path):
    convert(ui.page)
    recent(ui.page)
    expect(ui.page.locator("#recentHint")).to_contain_text("서버를 끄면 사라집니다")
    keep_results(ui, tmp_path)
    recent(ui.page)
    expect(ui.page.locator("#recentHint")).to_contain_text("30일")
    expect(ui.page.locator("#recentHint")).to_contain_text("소리")


def test_a_result_can_be_deleted_from_the_recent_list(ui, tmp_path):
    keep_results(ui, tmp_path)
    convert(ui.page, "첫째.wav")
    convert(ui.page, "둘째.wav")
    said = []
    answers = [False, True, True]
    ui.page.on("dialog", lambda d: (said.append(d.message), d.accept() if answers.pop(0) else d.dismiss()))
    expect(recent(ui.page)).to_have_count(2)
    remove = ui.page.get_by_role("button", name="첫째.wav 지우기")
    remove.click()
    assert "첫째.wav" in said[0]
    expect(ui.page.locator("#recentList .open")).to_have_count(2)  # 지우지 않겠다고 했다
    remove.click()
    expect(ui.page.locator("#recentList .open")).to_have_count(1)
    expect(ui.page.locator("#resultTitle")).to_have_text("둘째.wav")  # 보던 것은 그대로
    assert len(list((tmp_path / "results").iterdir())) == 1
    ui.page.get_by_role("button", name="둘째.wav 지우기").click()  # 보던 것을 지우면 시작 화면으로
    expect(ui.page.locator("#empty")).to_be_visible()
    expect(ui.page.locator("#recent")).to_be_hidden()
    assert not list((tmp_path / "results").iterdir())
    ui.page.reload()
    expect(ui.page.locator("#empty")).to_be_visible()


def test_a_result_that_could_not_be_kept_says_so(ui, tmp_path):
    (tmp_path / "results").write_text("", encoding="utf-8")  # 폴더 자리에 파일이 있다
    keep_results(ui, tmp_path)
    convert(ui.page)
    expect(ui.page.locator("#status.err")).to_contain_text("저장하지 못했습니다")
    ui.page.click("#home")
    (tmp_path / "results").unlink()
    convert(ui.page)
    expect(ui.page.locator("#status")).to_have_text("")
    (tmp_path / "results").rename(tmp_path / "moved")
    (tmp_path / "results").write_text("", encoding="utf-8")
    retype(ui.page, 3, "박하늘입니다.")
    expect(ui.page.locator("#status.err")).to_contain_text("저장하지 못했습니다")


def test_more_results_are_listed_than_the_server_keeps_in_memory(ui, tmp_path):
    keep_results(ui, tmp_path)
    convert(ui.page)
    ui.page.click("#home")
    (first,) = (tmp_path / "results").iterdir()
    ids = [f"{i:012x}" for i in range(30)]
    for job_id in ids:
        (tmp_path / "results" / f"{job_id}.json").write_text(first.read_text(encoding="utf-8").replace(first.stem, job_id), encoding="utf-8")
    ui.page.evaluate("ids => localStorage.setItem('wav2txt-recent', JSON.stringify(ids.map((job) => ({ job }))))", ids)
    ui.page.reload()
    expect(recent(ui.page)).to_have_count(30)
    ui.page.keyboard.press("Escape")
    convert(ui.page)
    expect(recent(ui.page)).to_have_count(31)


def test_several_files_are_converted_one_after_another(ui):
    pick(ui.page, "가.wav", "나.wav", "다.wav", broken=["나.wav"])
    expect(ui.page.locator("#fileName")).to_have_text("가.wav 외 2개")
    ui.page.click("#run")
    expect(ui.page.locator("#progress")).to_be_hidden(timeout=15000)
    expect(ui.page.locator("#resultTitle")).to_have_text("가.wav")
    expect(ui.page.locator("#status")).to_contain_text("3개 가운데 2개를 변환했습니다")
    expect(ui.page.locator("#status")).to_contain_text("나.wav")
    items = recent(ui.page)
    expect(items).to_have_count(2)
    expect(items.nth(0)).to_contain_text("다.wav")
    items.nth(0).click()
    expect(ui.page.locator("#resultTitle")).to_have_text("다.wav")


def test_stopping_several_files_keeps_the_finished_ones(ui):
    pick(ui.page, "가.wav", "나.wav", "다.wav")
    ui.pipeline.gate = gate = threading.Event()
    ui.page.click("#run")
    expect(ui.page.locator("#progTitle")).to_contain_text("1/3")
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.pipeline.gate = threading.Event()  # 둘째 파일은 멈춰 둔다
    gate.set()
    expect(ui.page.locator("#progTitle")).to_contain_text("2/3")
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.page.click("#progStop")
    expect(ui.page.locator("#progress")).to_be_hidden()
    expect(ui.page.locator("#resultTitle")).to_have_text("가.wav")
    expect(ui.page.locator("#status")).to_contain_text("멈췄습니다")
    assert len(ui.app.jobs) == 2  # 셋째 파일은 보내지 않았다


def test_too_many_files_at_once_are_refused(ui):
    pick(ui.page, *(f"{i}.wav" for i in range(21)))
    expect(ui.page.locator("#status.err")).to_contain_text("20개")
    expect(ui.page.locator("#run")).to_be_disabled()


# ---------------------------------------------------------------- 서버 연결


def look_again(page):
    """탭으로 돌아온 것처럼 해서 서버 상태를 바로 확인하게 한다 (보통은 5초마다)."""
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")


def test_a_lost_server_is_shown_and_names_are_saved_when_it_is_back(ui):
    convert(ui.page)
    ui.page.route("**/api/**", lambda route: route.abort())
    rename(ui.page, "고객", "박 선생님")
    expect(ui.page.locator("#modelPill")).to_have_text("서버 연결 안 됨")
    expect(ui.page.locator("#status.err")).to_contain_text("바꾼 이름을 저장하지 못했습니다")
    shows_names(ui.page, "상담원", "박 선생님")
    ui.page.unroute("**/api/**")
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#status")).to_contain_text("바꾼 이름을 저장했습니다")
    assert [job.names for job in ui.app.jobs.values()] == [{"화자2": "박 선생님"}]


def test_a_lost_server_is_noticed_without_doing_anything(ui):
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    ui.page.route("**/api/**", lambda route: route.abort())
    expect(ui.page.locator("#modelPill")).to_have_text("서버 연결 안 됨", timeout=9000)


def test_a_restarted_server_says_the_transcript_is_only_on_the_screen(ui):
    convert(ui.page)
    ui.page.route("**/api/**", lambda route: route.abort())
    look_again(ui.page)
    expect(ui.page.locator("#modelPill")).to_have_text("서버 연결 안 됨")
    ui.app.jobs.clear()
    ui.page.unroute("**/api/**")
    expect(ui.page.locator("#status.err")).to_contain_text("서버에 남아 있지 않습니다")
    expect(ui.page.locator("#transcript")).to_contain_text("박하늘이요.")


def test_a_recording_can_be_ended_while_the_server_is_away(ui):
    record(ui.page)
    ui.page.route("**/api/**", lambda route: route.abort())
    expect(ui.page.locator("#modelPill")).to_have_text("서버 연결 안 됨", timeout=9000)
    expect(ui.page.get_by_role("button", name="녹음 끝내기")).to_be_enabled()
    ui.page.unroute("**/api/**")
    ui.page.get_by_role("button", name="녹음 끝내기").click()
    shows_names(ui.page, "상담원", "고객")


# ---------------------------------------------------------------- 마이크


def record(page):
    if BROWSER != "chrome":
        pytest.skip("소리 파일을 마이크처럼 들려주는 기능은 Chrome에만 있다")
    page.click("#rec")
    expect(page.locator("#liveTitle")).to_have_text("녹음 중")
    expect(page.locator("#liveLines .utt").first).to_contain_text("회의를 시작하겠습니다.", timeout=15000)


def test_a_microphone_recording_becomes_a_result_that_can_be_saved(ui):
    record(ui.page)
    expect(ui.page.locator("#run")).to_be_hidden()  # 녹음하는 동안에는 녹음 끝내기만 남는다
    expect(ui.page.locator("#setupToggle")).to_be_hidden()
    ui.page.get_by_role("button", name="녹음 끝내기").click()
    shows_names(ui.page, "상담원", "고객")
    expect(ui.page.locator("#live")).to_be_hidden()
    expect(ui.page.locator("#play")).to_be_enabled()
    with ui.page.expect_download() as info:
        ui.page.get_by_role("button", name="녹음 저장").click()
    assert info.value.suggested_filename.startswith("마이크-") and info.value.suggested_filename.endswith(".wav")
    convert(ui.page)
    expect(ui.page.get_by_role("button", name="녹음 저장")).to_be_hidden()  # 파일은 이미 사용자가 가지고 있다


def test_a_recording_stopped_before_its_speakers_can_be_converted_again(ui):
    record(ui.page)
    ui.pipeline.gate = threading.Event()
    ui.page.get_by_role("button", name="녹음 끝내기").click()
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.page.click("#progStop")
    expect(ui.page.locator("#liveTitle")).to_contain_text("화자 구분 없음")
    expect(ui.page.locator("#liveLines")).to_contain_text("회의를 시작하겠습니다.")
    ui.pipeline.gate = None
    ui.page.click("#run")  # 설정이 저절로 열려 바로 다시 변환할 수 있다
    shows_names(ui.page, "상담원", "고객")


# ---------------------------------------------------------------- 새로 고침


def test_reload_brings_back_the_transcript_names_sound_and_summary(ui):
    convert(ui.page, "3월 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    before = txt(ui.page)

    ui.page.reload()
    expect(ui.page.locator("#result")).to_be_visible()
    shows_names(ui.page, "상담원", "박 선생님")
    assert txt(ui.page) == before
    expect(ui.page.locator("#summaryText")).to_contain_text("납품은 금요일")
    expect(ui.page.locator("#summaryNote")).not_to_contain_text("대본이 바뀌었습니다")
    ui.page.wait_for_function("document.getElementById('audio').duration === 12")
    expect(ui.page.locator("#run")).to_be_disabled()  # 고른 파일까지 되살리지는 않는다
    with ui.page.expect_download() as info:
        ui.page.click("#download")
    assert saved_as(info.value) == "3월 통화.txt"


def test_a_summary_older_than_the_names_says_so_after_a_reload(ui):
    convert(ui.page)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    ui.page.reload()
    expect(ui.page.locator("#summaryNote")).to_contain_text("대본이 바뀌었습니다")


def test_reload_during_a_conversion_goes_on_waiting(ui):
    ui.pipeline.gate = threading.Event()
    ui.page.set_input_files("#file", {"name": "통화.wav", "mimeType": "audio/wav", "buffer": wav()})
    ui.page.click("#run")
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    asked = []
    ui.page.on("dialog", lambda d: (asked.append(d.type), d.accept()))  # 탭을 닫으면 잃으므로 브라우저가 먼저 묻는다
    ui.page.reload()
    assert asked == ["beforeunload"]
    expect(ui.page.locator("#progStage")).to_contain_text("화자 분리 중")
    ui.pipeline.gate.set()
    shows_names(ui.page, "상담원", "고객")
    expect(ui.page.locator("#progress")).to_be_hidden()


def test_a_cleared_result_does_not_come_back(ui):
    convert(ui.page)
    open_setup(ui.page)
    ui.page.click("#reset")
    expect(ui.page.locator("#empty")).to_be_visible()
    ui.page.reload()
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#empty")).to_be_visible()


def test_a_result_the_server_no_longer_has_is_explained(ui):
    convert(ui.page)
    ui.app.jobs.clear()  # 서버를 다시 켰거나 작업이 많이 쌓여 밀려났다
    ui.page.reload()
    expect(ui.page.locator("#status")).to_contain_text("남아 있지 않습니다")
    expect(ui.page.locator("#empty")).to_be_visible()
    ui.page.reload()
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#status")).to_have_text("")  # 한 번만 알린다


def test_the_transcript_comes_back_even_without_its_sound(ui):
    convert(ui.page)
    ui.app.file_audio_kept.clear()
    ui.page.reload()
    shows_names(ui.page, "상담원", "고객")
    expect(ui.page.locator("#status")).to_contain_text("녹음은")


def test_a_cancelled_conversion_is_forgotten(ui):
    ui.pipeline.gate = threading.Event()
    ui.page.set_input_files("#file", {"name": "통화.wav", "mimeType": "audio/wav", "buffer": wav()})
    ui.page.click("#run")
    ui.page.click("#progStop")
    expect(ui.page.locator("#status")).to_contain_text("취소했습니다")
    ui.page.reload()
    expect(ui.page.locator("#modelPill")).to_have_text("모델 준비됨")
    expect(ui.page.locator("#status")).to_have_text("")


def test_lines_of_a_recording_without_speakers_come_back(ui):
    # 마이크 녹음의 화자 붙이기만 취소하면 받아쓴 줄이 결과다
    job = ui.app._new_job("마이크 녹음", SimpleNamespace(), kind="live")
    job.lines = [{"start": 0.0, "end": 2.0, "text": "회의를 시작하겠습니다."}]
    job.finished, job.status = time.time(), "cancelled"
    ui.page.evaluate("id => sessionStorage.setItem('wav2txt-view', JSON.stringify({ job: id }))", job.id)
    ui.page.reload()
    expect(ui.page.locator("#liveLines")).to_be_visible()
    expect(ui.page.locator("#liveLines")).to_contain_text("회의를 시작하겠습니다.")
    expect(ui.page.locator("#liveTitle")).to_contain_text("화자 구분 없음")


# ---------------------------------------------------------------- 줄 고치기


def row(page, i):
    return page.locator("#transcript .utt").nth(i)


def shows_line(page, i, who, text):
    expect(row(page, i).locator(".who")).to_have_text(who)
    expect(row(page, i).locator(".text")).to_have_text(text)


def set_speaker(page, i, label):
    row(page, i).locator(".who").click()
    row(page, i).locator("select").select_option(label=label)


def retype(page, i, text, key="Enter"):
    row(page, i).get_by_role("button", name="고치기").click()
    page.locator("#transcript textarea").fill(text)
    if key:
        page.locator("#transcript textarea").press(key)


def test_a_line_can_be_given_to_the_other_speaker(ui):
    convert(ui.page)
    set_speaker(ui.page, 5, "상담원")
    shows_line(ui.page, 5, "상담원", "잠시만 기다려 주세요.")
    shows_names(ui.page, "상담원", "고객")
    assert txt(ui.page)[4:] == ["상담원: 네,", "상담원: 잠시만 기다려 주세요."]
    set_speaker(ui.page, 5, "새 화자 (화자3)")
    shows_line(ui.page, 5, "화자3", "잠시만 기다려 주세요.")
    shows_names(ui.page, "상담원", "고객", "화자3")


def test_wrong_words_can_be_retyped_and_put_back(ui):
    convert(ui.page)
    retype(ui.page, 3, "박하늘입니다.")
    shows_line(ui.page, 3, "고객", "박하늘입니다.")
    assert txt(ui.page)[3] == "고객: 박하늘입니다."
    expect(row(ui.page, 3)).to_contain_text("고침")
    retype(ui.page, 3, "잘못 적은 말", key="Escape")
    shows_line(ui.page, 3, "고객", "박하늘입니다.")
    row(ui.page, 3).get_by_role("button", name="고치기").click()
    ui.page.get_by_role("button", name="원래대로").click()
    shows_line(ui.page, 3, "고객", "박하늘이요.")
    expect(row(ui.page, 3)).not_to_contain_text("고침")


def test_a_line_can_be_split_and_each_half_given_a_speaker(ui):
    convert(ui.page)
    retype(ui.page, 2, "확인해 드리겠습니다.", key="Shift+Enter")
    ui.page.keyboard.type("성함이 어떻게 되세요?")
    ui.page.keyboard.press("Enter")
    expect(ui.page.locator("#transcript .utt")).to_have_count(len(CALL) + 1)
    set_speaker(ui.page, 3, "고객")
    shows_line(ui.page, 2, "상담원", "확인해 드리겠습니다.")
    shows_line(ui.page, 3, "고객", "성함이 어떻게 되세요?")
    # 나뉜 줄도 자기 소리에서 재생된다: 다섯 단어짜리 줄(4~5.8초)의 셋째 단어
    row(ui.page, 3).locator(".time").click()
    ui.page.wait_for_function("document.getElementById('audio').currentTime >= 4.7")


def test_an_emptied_line_leaves_the_txt_but_can_come_back(ui):
    convert(ui.page)
    retype(ui.page, 4, "")
    expect(row(ui.page, 4)).to_contain_text("지운 줄")
    assert len(txt(ui.page)) == len(CALL) - 1
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    assert len(txt(ui.page)) == len(CALL) - 1  # 이름을 바꾼 TXT에도 나오지 않는다
    row(ui.page, 4).get_by_role("button", name="고치기").click()
    ui.page.get_by_role("button", name="원래대로").click()
    shows_line(ui.page, 4, "상담원", "네,")


def test_fixed_lines_survive_the_dictionary_switch_and_a_reload(ui):
    convert(ui.page)
    retype(ui.page, 3, "박하늘입니다.")
    shows_line(ui.page, 3, "고객", "박하늘입니다.")
    open_setup(ui.page)
    ui.page.uncheck("#useTerms")
    shows_line(ui.page, 1, "고객", "의자 색이 다르게 왔어요.")
    shows_line(ui.page, 3, "고객", "박하늘입니다.")
    ui.page.reload()
    shows_line(ui.page, 3, "고객", "박하늘입니다.")


def test_listening_and_renaming_do_not_lose_what_is_being_typed(ui):
    convert(ui.page)
    retype(ui.page, 3, "박하늘 고객입", key=None)
    row(ui.page, 3).locator(".time").click()  # 다시 들으면서 고친다
    ui.page.wait_for_function("document.getElementById('audio').currentTime >= 6")
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    box = ui.page.locator("#transcript textarea")
    expect(box).to_have_value("박하늘 고객입")
    # 다른 줄을 고치러 가면 적던 줄을 저장한다
    row(ui.page, 1).get_by_role("button", name="고치기").click()
    expect(box).to_have_value("의자색이 다르게 왔어요.")
    shows_line(ui.page, 3, "박 선생님", "박하늘 고객입")


def test_a_fix_that_cannot_be_saved_keeps_the_typed_text(ui):
    convert(ui.page)
    ui.app.jobs.clear()
    retype(ui.page, 3, "박하늘입니다.")
    expect(ui.page.locator("#transcript [role=alert]")).to_contain_text("서버에 남아 있지 않아")
    expect(ui.page.locator("#transcript textarea")).to_have_value("박하늘입니다.")


def test_typed_text_survives_when_only_the_change_before_it_was_saved(ui):
    convert(ui.page)
    sent = []

    def second_one_fails(route):
        sent.append(1)
        ui.page.wait_for_timeout(200)  # 화자를 바꾸는 요청이 끝나기 전에 글자까지 저장하게 한다
        route.abort() if len(sent) == 2 else route.continue_()

    ui.page.route("**/lines", second_one_fails)
    retype(ui.page, 3, "박하늘입니다.", key=None)
    set_speaker(ui.page, 1, "상담원")
    ui.page.get_by_role("button", name="저장", exact=True).click()
    expect(ui.page.locator("#transcript [role=alert]")).to_contain_text("저장하지 못했습니다")
    shows_line(ui.page, 1, "상담원", "의자색이 다르게 왔어요.")
    expect(ui.page.locator("#transcript textarea")).to_have_value("박하늘입니다.")


def test_a_summary_says_when_a_line_was_fixed_after_it(ui):
    convert(ui.page)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    retype(ui.page, 3, "박하늘입니다.")
    expect(ui.page.locator("#summaryNote")).to_contain_text("대본이 바뀌었습니다")


# ---------------------------------------------------------------- 정답 원고


def test_references_are_offered_only_when_the_server_was_started_for_them(ui, tmp_path):
    convert(ui.page)
    expect(ui.page.locator("#saveReference")).to_be_hidden()
    ui.app.references_dir = tmp_path / "calls"
    ui.page.reload()
    expect(ui.page.locator("#saveReference")).to_be_visible()
    retype(ui.page, 3, "박하늘입니다.", key=None)
    ui.page.click("#saveReference")  # 적던 줄까지 저장한다
    expect(ui.page.locator("#status")).to_contain_text("정답 원고를 저장했습니다")
    saved = (tmp_path / "calls" / "통화" / "reference.txt")
    assert "화자2: 박하늘입니다." in saved.read_text(encoding="utf-8").splitlines()

    convert(ui.page)
    expect(ui.page.locator("#transcript")).to_contain_text("박하늘이요.")
    answers = iter(["dismiss", "accept"])
    ui.page.on("dialog", lambda d: getattr(d, next(answers))())
    ui.page.click("#saveReference")
    expect(ui.page.locator("#status")).to_contain_text("저장하지 않았습니다")
    assert "화자2: 박하늘입니다." in saved.read_text(encoding="utf-8")
    ui.page.click("#saveReference")
    expect(ui.page.locator("#status")).to_contain_text("정답 원고를 저장했습니다")
    assert "화자2: 박하늘이요." in saved.read_text(encoding="utf-8")


# ---------------------------------------------------------------- 고친 말을 용어 사전으로


def offered(page):
    return page.locator("#transcript .offer .chip")


def test_a_fixed_word_can_be_sent_to_the_dictionary(ui):
    convert(ui.page)
    retype(ui.page, 3, "박하얀이요.")
    expect(offered(ui.page)).to_have_text(["박하늘 → 박하얀"])  # 뒤에 붙은 말(이요)은 뺀다
    offered(ui.page).click()
    new = ui.page.locator("#terms .item").first
    expect(new.locator(".canonical")).to_have_value("박하얀")
    expect(new.locator(".variants")).to_have_value("박하늘")
    assert "박하얀" not in ui.terms.read_text(encoding="utf-8")  # 저장을 눌러야 들어간다
    ui.page.locator("#termsSave").click()
    expect(ui.page.locator("#terms")).to_be_hidden()
    assert "박하얀 = 박하늘" in ui.terms.read_text(encoding="utf-8")
    expect(offered(ui.page)).to_have_count(0)


def test_a_fixed_word_joins_the_term_that_is_already_there(ui):
    ui.pipeline.rows = [("화자1", "여기 고객샌터 맞나요?"), ("화자2", "네.")]
    ui.terms.write_text("푸른가구 = 푸른 가구\n고객센터 = 고갱센터\n", encoding="utf-8")
    convert(ui.page)
    retype(ui.page, 0, "여기 고객센터 맞나요?")
    offered(ui.page).click()
    expect(ui.page.locator("#terms .item .variants")).to_have_value("고갱센터, 고객샌터")
    ui.page.locator("#termsSave").click()
    expect(ui.page.locator("#terms")).to_be_hidden()
    assert ui.terms.read_text(encoding="utf-8") == "푸른가구 = 푸른 가구\n고객센터 = 고갱센터, 고객샌터\n"


@pytest.mark.parametrize(("said", "typed", "pairs"), [
    ("푸른가게 고갱센터입니다.", "푸른가구 고객센터입니다.", ["푸른가게 → 푸른가구", "고갱센터 → 고객센터"]),
    ("의자 다리가 흔들려요.", "의자다리가 흔들려요.", ["의자 다리 → 의자다리"]),
    ("내일 세 시에 가요", "내일 세 시에 가요.", []),  # 문장부호만
    ("내일 3시에 가요.", "내일 4시에 가요.", []),  # 숫자만 바뀐 것은 용어가 아니다
    ("네가 할게요.", "제가 할게요.", []),  # 한 글자짜리는 엉뚱한 말까지 고친다
    ("내일 가요.", "내일 꼭 가요.", []),
    ("아 그 뭐지 그러니까 내일 가요.", "내일 가요.", []),
    ("하나 둘 셋 넷 다섯", "전혀 다른 말로 새로 적은 줄", []),
])
def test_only_words_worth_a_dictionary_line_are_offered(ui, said, typed, pairs):
    ui.pipeline.rows = [("화자1", said), ("화자2", "네.")]
    convert(ui.page)
    retype(ui.page, 0, typed)
    expect(row(ui.page, 0).locator(".text")).to_have_text(typed)
    expect(offered(ui.page)).to_have_text(pairs)


def test_the_offer_can_be_put_away_and_follows_the_last_fix(ui):
    convert(ui.page)
    retype(ui.page, 3, "박하얀이요.")
    expect(row(ui.page, 3).locator(".offer")).to_be_visible()
    retype(ui.page, 1, "의자색이 까맣게 왔어요.")
    expect(row(ui.page, 3).locator(".offer")).to_have_count(0)
    expect(offered(ui.page)).to_have_text(["다르게 → 까맣게"])
    ui.page.get_by_role("button", name="추가하지 않기").click()
    expect(ui.page.locator("#transcript .offer")).to_have_count(0)
    retype(ui.page, 3, "박하늘이요.")
    expect(offered(ui.page)).to_have_count(1)
    convert(ui.page)
    expect(offered(ui.page)).to_have_count(0)


def test_nothing_is_offered_without_a_dictionary(ui):
    ui.app.terms = None
    ui.page.reload()
    convert(ui.page)
    retype(ui.page, 3, "박하얀이요.")
    expect(row(ui.page, 3).locator(".text")).to_have_text("박하얀이요.")
    expect(offered(ui.page)).to_have_count(0)


# ---------------------------------------------------------------- 여러 결과를 한꺼번에


def test_all_recent_transcripts_come_in_one_zip(ui):
    convert(ui.page, "첫 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    convert(ui.page, "주간 회의.wav")
    expect(recent(ui.page)).to_have_count(2)
    with ui.page.expect_download() as got:
        ui.page.get_by_role("button", name="모두 받기").click()
    assert got.value.suggested_filename.startswith("wav2txt-") and got.value.suggested_filename.endswith(".zip")
    with zipfile.ZipFile(got.value.path()) as z:
        assert sorted(z.namelist()) == ["주간 회의.txt", "첫 통화.txt"]
        assert "] 박 선생님: 의자색이 다르게 왔어요." in z.read("첫 통화.txt").decode("utf-8")


def test_a_summary_that_is_ready_at_once_is_shown(ui):
    """시작했다는 답이 오기 전에 요약이 끝났을 때."""
    def answer_late(route):
        answer = route.fetch()
        job = answer.json()
        while job["status"] == "running":
            time.sleep(0.05)
            job = ui.page.request.get(f"{ui.page.url}api/summary/{job['id']}").json()
        route.fulfill(response=answer, json=job)

    convert(ui.page)
    ui.page.route("**/api/summary?*", answer_late)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryNote")).to_contain_text("완료")
    expect(ui.page.locator("#summaryText")).to_contain_text("금요일")


def test_every_result_without_a_summary_is_summarized_in_turn(ui):
    for name in ("첫 통화.wav", "둘째 통화.wav", "셋째 통화.wav"):
        convert(ui.page, name)
    ui.page.click("#summaryRun")
    expect(ui.page.locator("#summaryFoot")).to_be_visible()
    recent(ui.page).nth(2).click()
    expect(ui.page.locator("#resultTitle")).to_have_text("첫 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    asked = len(ui.ollama.chats)
    expect(recent(ui.page)).to_have_count(3)
    ui.page.get_by_role("button", name="모두 요약").click()
    expect(ui.page.locator("#status")).to_contain_text("2건을 요약했습니다")
    assert len(ui.ollama.chats) == asked + 2  # 이미 요약한 것은 다시 하지 않는다
    expect(ui.page.locator("#recentList li", has_text="요약")).to_have_count(3)
    # 보고 있던 결과에도 바로 나오고, 화면이 만든 대본과 같아 '대본이 바뀌었다'고 하지 않는다
    expect(ui.page.locator("#summaryText")).to_contain_text("금요일")
    expect(ui.page.locator("#summaryNote")).not_to_contain_text("바뀌었습니다")
    ui.page.get_by_role("button", name="모두 요약").click()
    expect(ui.page.locator("#status")).to_contain_text("모두 요약되어 있습니다")


def test_summarizing_everything_can_be_stopped_and_goes_on_later(ui):
    convert(ui.page, "첫 통화.wav")
    convert(ui.page, "둘째 통화.wav")
    ui.ollama.gate = threading.Event()
    expect(recent(ui.page)).to_have_count(2)
    ui.page.get_by_role("button", name="모두 요약").click()
    expect(ui.page.locator("#recentCount")).to_contain_text("요약 1/2")
    ui.page.get_by_role("button", name="모두 요약 멈추기").click()
    expect(ui.page.locator("#recentCount")).not_to_contain_text("요약")
    assert ui.ollama.hung_up.wait(5)
    ui.ollama.gate = None
    ui.page.get_by_role("button", name="모두 요약").click()
    expect(ui.page.locator("#status")).to_contain_text("2건을 요약했습니다")


def test_a_summary_that_fails_does_not_stop_the_others(ui):
    convert(ui.page, "첫 통화.wav")
    convert(ui.page, "둘째 통화.wav")
    ui.ollama.refusal = (500, "메모리가 모자랍니다")
    expect(recent(ui.page)).to_have_count(2)
    ui.page.get_by_role("button", name="모두 요약").click()
    expect(ui.page.locator("#status.err")).to_contain_text("2건은 요약하지 못했습니다")
    expect(ui.page.locator("#status.err")).to_contain_text("메모리가 모자랍니다")
    assert len(ui.ollama.chats) >= 2


def test_without_a_summarizer_there_is_only_the_download(ui):
    ui.app.summarizer = None
    ui.page.reload()
    convert(ui.page)
    expect(recent(ui.page)).to_have_count(1)
    expect(ui.page.get_by_role("button", name="모두 받기")).to_be_visible()
    expect(ui.page.get_by_role("button", name="모두 요약")).to_be_hidden()
