"""대본 요약: 이 컴퓨터의 Ollama에만 대본을 보내고, 잘린 대본·끊긴 답을 온전한 요약처럼 돌려주지 않는다."""

import os
import subprocess
import sys
import threading
import time

import pytest
from fake_ollama import LOCAL, SUMMARY

from wav2txt.summary import DEFAULT_MODEL, Summarizer, SummaryCancelled, SummaryError, read_sections, summary_path

TXT = "[00:00:00 - 00:00:02] 상담원: 언제 받으시겠어요?\n[00:00:02 - 00:01:05] 고객: 금요일이요. (동시 발화: 상담원)\n"


def test_transcript_is_summarized_by_the_chosen_model(ollama):
    seen = []
    text = Summarizer(ollama.url).summarize(TXT, on_text=seen.append)
    assert text == "".join(SUMMARY).strip()
    assert seen[0] == SUMMARY[0] and seen[-1] == "".join(SUMMARY)  # 쓰는 대로 지금까지의 글을 알려 준다
    chat = ollama.chats[0]
    assert chat["model"] == DEFAULT_MODEL == LOCAL
    sent = chat["messages"][-1]["content"]
    assert "상담원: 언제 받으시겠어요?\n고객: 금요일이요. (동시 발화: 상담원)" in sent  # 줄마다 붙는 시각은 빼고 보낸다
    Summarizer(ollama.url, "small").summarize(TXT)  # 태그를 적지 않으면 Ollama처럼 latest로 본다
    assert ollama.chats[1]["model"] == "small:latest"


def test_model_is_told_who_speaks_in_the_transcript(ollama):
    # 화자 분리가 두 사람을 하나로 묶은 대본에서 모델이 '화자2'를 지어냈다
    def told(txt):
        Summarizer(ollama.url).summarize(txt)
        return ollama.chats[-1]["messages"][-1]["content"].split("</대본>")[1]

    assert "화자는 상담원, 고객입니다" in told(TXT)
    assert "화자는 상담원, 고객, 화자3입니다" in told(TXT.replace("(동시 발화: 상담원)", "(동시 발화: 상담원, 화자3)"))  # 겹쳐서만 말한 사람
    for one in ("화자1", "화자 미확인"):
        alone = told(f"[00:00:00 - 00:00:04] {one}: 세 시에 됩니까? 네, 됩니다.\n[00:00:09 - 00:00:11] {one}: 결론: 세 시로 함\n")
        assert "화자 이름 없이" in alone and "결론" not in alone
    assert "화자는" not in told("시각이 없는 다른 글\n장소: 본관")  # wav2txt가 만든 대본이 아니면 화자를 알 수 없다


def call(agent="상담원", customer="고객", greeting="안녕하세요. 푸른가구 고객센터입니다. 무엇을 도와드릴까요?"):
    lines = [(agent, greeting), (customer, "의자 색이 다르게 왔어요."), (agent, "확인해 드리겠습니다."), (customer, "네.")]
    return "".join(f"[00:00:{i:02d} - 00:00:{i:02d}] {who}: {text}\n" for i, (who, text) in enumerate(lines))


@pytest.mark.parametrize("transcript, agent, customer", [
    (call(), "상담원", "고객"),
    (call("화자2", "박 선생님"), "화자2", "박 선생님"),  # 이름을 바꿨어도 한 말로 안다
    (call(greeting="네."), "상담원", "고객"),  # 통화 중간부터 녹음되어 사용자가 이름을 정해 주었다
])
def test_a_call_to_a_service_desk_is_summarized_as_a_call(ollama, transcript, agent, customer):
    Summarizer(ollama.url).summarize(transcript)
    system, user = (m["content"] for m in ollama.chats[0]["messages"])
    titles = ["[문의 내용]", "[안내한 내용]", "[상담원이 할 일]", "[고객이 할 일]"]  # 회사가 챙길 일이 고객의 일에 묻히지 않게 나눈다
    assert [line for line in system.splitlines() if line in titles] == titles
    assert "[결정과 할 일]" not in system and "[주요 내용]" not in system
    assert f"상담원은 '{agent}', 고객은 '{customer}'" in user


@pytest.mark.parametrize("transcript", [
    call("김 대리", "이 과장", greeting="회의를 시작하겠습니다."),
    call("상담원", "상담원"),  # 한 사람으로 묶였다
    "시각도 이름도 없는 메모. 고객센터입니다. 무엇을 도와드릴까요?",
])
def test_other_talks_are_summarized_as_before(ollama, transcript):
    Summarizer(ollama.url).summarize(transcript)
    system, user = (m["content"] for m in ollama.chats[0]["messages"])
    assert "[주요 내용]" in system and "[결정과 할 일]" in system and "[상담원이 할 일]" not in system
    assert "상담원은" not in user


def test_long_transcript_is_never_cut_silently(ollama):
    # Ollama는 기본으로 넘치는 앞부분을 말없이 잘라 낸다. 자르지 말라고 하고, 필요한 만큼 자리를 달라고 한다
    long = "고객: " + "가" * 50_000
    Summarizer(ollama.url).summarize(long)
    chat = ollama.chats[0]
    assert chat["truncate"] is False and chat["shift"] is False
    assert chat["options"]["num_ctx"] >= 50_000 + chat["options"]["num_predict"]
    ollama.context_length = 8192
    Summarizer(ollama.url).summarize(long)
    assert ollama.chats[1]["options"]["num_ctx"] == 8192  # 모델이 볼 수 있는 길이를 넘겨 달라고 하지 않는다
    ollama.refusal = (400, "request (60000 tokens) exceeds the available context size (8192 tokens), try increasing it")
    with pytest.raises(SummaryError, match="대본이 이 모델이 한 번에 읽을 수 있는 길이보다 깁니다"):
        Summarizer(ollama.url).summarize(long)


def test_only_models_that_stay_on_this_computer_are_offered(ollama):
    assert Summarizer(ollama.url).models() == [LOCAL, "small:latest"]  # 임베딩 전용 모델과 인터넷으로 보내는 모델은 뺀다
    ollama.models.reverse()
    assert Summarizer(ollama.url, "small").models() == ["small:latest", LOCAL]  # 기본 모델이 맨 앞


def test_cloud_model_never_gets_the_transcript(ollama):
    with pytest.raises(SummaryError, match="인터넷"):
        Summarizer(ollama.url, "big:cloud").summarize(TXT)
    # 목록에 표시가 없어도(다른 이름으로 복사한 모델 등) 모델 정보를 다시 확인한다
    ollama.models.append({"name": "renamed:latest", "remote_host": "https://ollama.com:443"})
    with pytest.raises(SummaryError, match="인터넷"):
        Summarizer(ollama.url, "renamed").summarize(TXT)
    assert ollama.chats == []


def test_missing_model_and_stopped_ollama_say_what_to_do(ollama):
    with pytest.raises(SummaryError, match="ollama pull nothing:1b"):
        Summarizer(ollama.url, "nothing:1b").check()
    ollama.close()
    with pytest.raises(SummaryError, match="Ollama를 켠 뒤"):
        Summarizer(ollama.url).check()


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434/", "localhost:11434", "127.0.0.1", "http://[::1]:11434"])
def test_addresses_on_this_computer_are_accepted(url):
    assert Summarizer(url).port == 11434


@pytest.mark.parametrize("url", ["http://192.168.0.5:11434", "http://example.com", "https://127.0.0.1:11434", "http://127.0.0.1:port", "0.0.0.0:11434"])
def test_other_addresses_are_refused(url):
    with pytest.raises(SummaryError):
        Summarizer(url)


def test_settings_come_from_the_environment(monkeypatch, ollama):
    monkeypatch.setenv("WAV2TXT_OLLAMA_URL", ollama.url)
    monkeypatch.setenv("WAV2TXT_SUMMARY_MODEL", "small")
    assert Summarizer().check() == "small:latest"
    assert Summarizer(model=LOCAL).check() == LOCAL  # 직접 고른 것이 먼저


def test_nothing_to_summarize(ollama):
    with pytest.raises(SummaryError, match="요약할 말이 없습니다"):
        Summarizer(ollama.url).summarize(" \n")
    assert ollama.chats == []


def test_unfinished_answers_are_not_passed_off_as_a_summary(ollama):
    ollama.last = None
    with pytest.raises(SummaryError, match="끊겼습니다"):
        Summarizer(ollama.url).summarize(TXT)
    ollama.last = {"error": "model runner has unexpectedly stopped"}
    with pytest.raises(SummaryError, match="unexpectedly stopped"):
        Summarizer(ollama.url).summarize(TXT)
    ollama.last, ollama.parts = {"done": True, "done_reason": "stop"}, ["  \n"]
    with pytest.raises(SummaryError, match="빈 답"):
        Summarizer(ollama.url).summarize(TXT)
    ollama.last, ollama.parts = {"done": True, "done_reason": "length"}, ["- 하나\n- 둘"]
    assert "여기서 멈췄습니다" in Summarizer(ollama.url).summarize(TXT).splitlines()[-1]


def test_cancel_stops_the_model_too(ollama):
    ollama.gate, cancel = threading.Event(), threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(SummaryCancelled):
        Summarizer(ollama.url).summarize(TXT, cancel=cancel)
    assert time.monotonic() - started < 3
    assert ollama.hung_up.wait(3)  # 연결을 끊어야 Ollama가 계산을 멈춘다


def test_only_the_ollama_address_is_open_when_the_network_is_blocked(ollama):
    code = f"""
import socket
from wav2txt.offline import allow_local, block_network
from wav2txt.summary import Summarizer
block_network()
print(Summarizer({ollama.url!r}).models()[0])
def tried(connect):
    try: connect(); return "열림"
    except ConnectionError as err: return type(err).__name__
print(tried(lambda: socket.create_connection(("127.0.0.1", 9), 1)))
print(tried(lambda: socket.create_connection(("ollama.com", 443), 1)))
for host in ("10.0.0.1", "ollama.com"):
    try: allow_local(host, 443); print("허용")
    except ValueError: print("거절")
"""
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ}, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [LOCAL, "NetworkBlockedError", "NetworkBlockedError", "거절", "거절"]


def test_summary_file_name(tmp_path):
    assert summary_path(tmp_path / "회의 1.2차.txt") == tmp_path / "회의 1.2차.요약.txt"


def test_a_summary_is_read_back_by_its_titles():
    text = "[문의 내용]\n의자 색이 다르다고 함\n\n[상담원이 할 일]\n- 오늘 안에 전화하기로 함\n• 창고에 알리기로 함\n\n[고객이 할 일]\n- 없음\n"
    assert read_sections(text) == {"문의 내용": ["의자 색이 다르다고 함"], "상담원이 할 일": ["오늘 안에 전화하기로 함", "창고에 알리기로 함"], "고객이 할 일": []}
    assert read_sections("형식을 지키지 않은 글") == {}


def test_the_model_load_is_told_apart_from_the_writing(ollama):
    ollama.last = {"done": True, "done_reason": "stop", "load_duration": 3_700_000_000}
    timings = {}
    Summarizer(ollama.url).summarize(TXT, timings=timings)
    assert timings == {"load_summary": 3.7}
    ollama.last = {"done": True, "done_reason": "stop"}  # 다른 판의 Ollama가 알려 주지 않아도 요약은 된다
    Summarizer(ollama.url).summarize(TXT, timings=timings)
    assert timings == {"load_summary": 0.0}
