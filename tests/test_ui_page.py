"""화면(index.html)을 실제 브라우저로 눌러 보는 테스트. 대화는 모두 지어낸 것이다.

설치된 Chrome을 쓴다(없으면 playwright가 받아 둔 Chromium). 둘 다 없으면 건너뛴다.
"""

import io
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.terms import TermsStore
from wav2txt.ui.server import App, make_handler

sync_api = pytest.importorskip("playwright.sync_api", reason="화면 테스트에는 playwright가 필요합니다 (uv sync)")
expect = sync_api.expect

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
        self.rows, self.gate = rows, None

    def load(self, progress=None):
        return {}

    def run(self, audio, options, progress=lambda s: None):
        while self.gate is not None and not self.gate.wait(0.02):
            progress("화자 분리 중 · 목소리 특징 추출 40%")
        lines = spoken(self.rows)
        return Result(
            lines, [w for u in lines for w in u.words], [Turn(u.start, u.end, u.speaker) for u in lines], len(audio) / 16000,
            {"transcribe": 0.5, "diarize": 0.5},
        )


def wav(seconds=12.0):
    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, (np.sin(np.arange(int(seconds * 16000)) / 20) * 8000).astype(np.int16))
    return buffer.getvalue()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        for options in ({"channel": "chrome"}, {}):
            try:
                opened = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required", "--mute-audio"], **options)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("화면 테스트에 쓸 Chrome이나 Chromium이 없습니다")
        yield opened
        opened.close()


@pytest.fixture
def ui(browser, tmp_path):
    """가짜 변환기를 붙인 서버와, 그 화면을 연 탭."""
    terms = tmp_path / "terms.txt"
    terms.write_text("의자색 = 의자 색\n", encoding="utf-8")
    pipeline = FakePipeline()
    app = App(pipeline, {"device": "cpu", "model_dir": "/x", "models": {}}, terms=TermsStore(terms))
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
    yield SimpleNamespace(page=page, app=app, pipeline=pipeline, terms=terms)
    context.close()
    httpd.shutdown()
    httpd.server_close()
    assert errors == []


def convert(page, name="통화.wav"):
    page.set_input_files("#file", {"name": name, "mimeType": "audio/wav", "buffer": wav()})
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


def test_download_has_the_names_on_the_screen(ui):
    convert(ui.page, "3월 통화.wav")
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    with ui.page.expect_download() as info:
        ui.page.click("#download")
    assert info.value.suggested_filename == "3월 통화.txt"
    assert "] 박 선생님: 박하늘이요.\n" in open(info.value.path(), encoding="utf-8").read()


def test_a_new_conversion_forgets_old_names(ui):
    convert(ui.page)
    rename(ui.page, "고객", "박 선생님")
    shows_names(ui.page, "상담원", "박 선생님")
    ui.pipeline.rows = CALL[1:4]
    ui.page.click("#run")
    expect(ui.page.locator("#transcript .utt")).to_have_count(3)
    shows_names(ui.page, "화자2", "화자1")
