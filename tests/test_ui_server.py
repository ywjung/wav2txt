import html
import io
import json
import re
import shlex
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import quote
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.cli import build_parser
from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import JobCancelled, Result
from wav2txt.ui.server import App, make_handler, speech_spans


class FakePipeline:
    def __init__(self):
        self.calls = []
        self.chunks = []
        self.attributed = []

    def load(self, progress=None):
        return {}

    def run(self, audio, options, progress=lambda s: None):
        self.calls.append((len(audio), options))
        progress("받아쓰는 중")
        gate = getattr(self, "gate", None)  # 긴 작업 흉내: gate가 열릴 때까지 진행 알림을 계속 보낸다
        while gate is not None and not gate.wait(0.02):
            progress("화자 분리 중 · 목소리 특징 추출 40%")
        w1, w2 = Word("안녕하세요", 0.1, 0.6), Word("네", 0.8, 1.0)
        return Result(
            utterances=[Utterance("화자1", 0.1, 0.6, "안녕하세요", (w1,)), Utterance("화자2", 0.8, 1.0, "네", (w2,))],
            words=[w1, w2],
            turns=[Turn(0.0, 0.7, "화자1"), Turn(0.7, 1.0, "화자2")],
            duration=len(audio) / 16000,
            timings={"load_asr": 9.0, "transcribe": 0.5, "diarize": 0.5},
        )


    def transcribe_chunk(self, audio, options):
        self.chunks.append((len(audio), options))
        if getattr(self, "fail_next_chunk", False):
            self.fail_next_chunk = False
            raise RuntimeError("MPS out of memory")
        return [Word("안녕하세요.", 0.3, 0.8)]

    def attribute(self, audio, words, options, progress=lambda s: None, timings=None):
        self.attributed.append((len(audio), list(words), options, timings))
        utterances = [Utterance("화자1", w.start, w.end, w.text, (w,)) for w in words]
        return Result(utterances, list(words), [Turn(0.0, len(audio) / 16000, "화자1")], len(audio) / 16000,
                      {**(timings or {}), "diarize": 0.1})


def wav_bytes(seconds=1.0, sr=44100) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, np.zeros(int(seconds * sr), dtype=np.int16))
    return buf.getvalue()


@pytest.fixture
def server():
    pipeline = FakePipeline()
    app = App(pipeline, {"device": "cpu", "model_dir": "/x", "models": {}})
    app.preload()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", pipeline
    httpd.shutdown()
    httpd.server_close()


def request(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_index_and_info(server):
    base, _ = server
    status, body = request(base + "/")
    assert status == 200 and "wav2txt 테스트".encode() in body
    status, body = request(base + "/api/info")
    assert status == 200 and json.loads(body)["model_status"] == "ready"


UI_DIR = Path(__file__).parent.parent / "src" / "wav2txt" / "ui"


def test_help_page_is_served_and_linked(server):
    base, _ = server
    status, body = request(base + "/help")
    page = body.decode("utf-8")
    assert status == 200 and "<title>wav2txt 도움말</title>" in page
    assert page.count("<svg") >= 6  # 그림으로 설명한다
    assert 'href="/help"' in request(base + "/")[1].decode("utf-8")


def test_help_commands_run_as_they_are_copied():
    # 설치만 하면 PATH에 없으므로 짧은 이름은 "command not found"가 되고, zsh는 직접 친 명령 뒤의 '# 설명'을 파일 이름으로 읽는다
    page = (UI_DIR / "help.html").read_text(encoding="utf-8")
    codes = [html.unescape(re.sub(r"<[^>]+>", "", c)) for c in re.findall(r"<code>(.*?)</code>", page, re.S)]
    lines = [line.strip() for code in codes for line in code.splitlines()]
    commands = [line for line in lines if re.match(r"(\S*/bin/)?wav2txt(-ui)?(\s|$)", line)]
    commands = [line for line in commands if line != "wav2txt"]  # 짧게 쓰는 방법을 설명하는 문장 속의 이름
    assert len(commands) >= 7
    for command in commands:
        program, *args = shlex.split(command)
        assert program in ("~/wav2txt/bin/wav2txt", "~/wav2txt/bin/wav2txt-ui"), command
        assert "#" not in command
        if program.endswith("/wav2txt") and args != ["--help"]:
            build_parser().parse_args(args)  # 없는 옵션이면 SystemExit


@pytest.mark.parametrize("name", ["index.html", "help.html"])
def test_pages_use_nothing_from_outside(name):
    # 인터넷이 없는 컴퓨터에서 연다: 밖에서 받아 오는 글꼴·스크립트·그림이 있으면 안 된다

    page = (UI_DIR / name).read_text(encoding="utf-8")
    loaded = re.findall(r"""(?:src|href|action)\s*=\s*["']([^"']+)|url\(\s*["']?([^"')]+)|@import\s+["']([^"']+)""", page)
    outside = [u for found in loaded for u in found if u and not u.startswith(("/", "#", "data:"))]
    assert outside == []


def test_help_page_uses_the_same_colours_as_the_main_page():

    def tokens(name):
        css = (UI_DIR / name).read_text(encoding="utf-8")
        return dict(re.findall(r"(--[\w-]+):\s*(light-dark\([^;]+\));", css))

    main, page = tokens("index.html"), tokens("help.html")
    assert page and {k: v for k, v in page.items() if k in main} == {k: main[k] for k in page if k in main}
    assert {"--bg", "--panel", "--text", "--accent", "--spk0", "--spk1", "--spk2"} <= set(page)


def _luminance(colour: str) -> float:
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_speaker_names_are_readable_in_both_themes():
    # 대본의 화자 이름(13px 굵은 글씨)은 화자 색으로 쓴다. 보통 줄과 지금 재생 중인 줄의 바탕 모두에서 명암비 4.5:1 이상이어야 한다
    found = re.findall(r"--([\w-]+):\s*light-dark\((#[0-9a-f]{6}),\s*(#[0-9a-f]{6})\)", (UI_DIR / "index.html").read_text(encoding="utf-8"))
    tokens = {name: (light, dark) for name, light, dark in found}
    speakers = sorted(name for name in tokens if re.fullmatch(r"spk\d", name))
    assert len(speakers) == 8
    for theme in (0, 1):
        for name in speakers:
            for ground in ("panel", "current-bg"):
                lighter, darker = sorted((_luminance(tokens[name][theme]), _luminance(tokens[ground][theme])), reverse=True)
                ratio = (lighter + 0.05) / (darker + 0.05)
                assert ratio >= 4.5, f"{name} on {ground} ({'dark' if theme else 'light'}): {ratio:.2f}"


def test_job_roundtrip(server):
    base, pipeline = server
    status, body = request(
        base + "/api/jobs?language=ko&num_speakers=2",
        data=wav_bytes(1.0),
        headers={"X-Filename": "%ED%85%8C%EC%8A%A4%ED%8A%B8.wav"},
    )
    assert status == 202
    job = json.loads(body)
    assert job["filename"] == "테스트.wav"

    for _ in range(50):
        job = json.loads(request(f"{base}/api/jobs/{job['id']}")[1])
        if job["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job["error"]
    result = job["result"]
    assert result["speakers"] == ["화자1", "화자2"]
    assert result["utterances"][0]["words"][0]["text"] == "안녕하세요"
    assert result["txt"].startswith("[00:00:00 - 00:00:00] 화자1: 안녕하세요")
    assert result["rtf"] == 1.0  # 처리 1초(모델 로딩 제외) / 오디오 1초
    assert result["spans"] == [
        {"speaker": "화자1", "start": 0.1, "end": 0.6},
        {"speaker": "화자2", "start": 0.8, "end": 1.0},
    ]

    samples, options = pipeline.calls[0]
    assert samples == 16000  # 44.1kHz → 16kHz로 변환되어 전달
    assert options.num_speakers == 2 and options.language == "ko"


def test_rejects_bad_options_and_empty_body(server):
    base, _ = server
    assert request(base + "/api/jobs?num_speakers=0", data=wav_bytes())[0] == 400
    assert request(base + "/api/jobs?transcript_mode=x", data=wav_bytes())[0] == 400
    assert request(base + "/api/jobs", data=b"")[0] == 400


def test_unknown_job_and_path(server):
    base, _ = server
    assert request(base + "/api/jobs/nope")[0] == 404
    assert request(base + "/nope")[0] == 404


def test_unsupported_method_does_not_crash_logging(server, capfd):
    base, _ = server
    req = urllib.request.Request(base + "/", method="DELETE")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=5)
    assert err.value.code == 501
    assert "Traceback" not in capfd.readouterr().err


def test_broken_audio_reports_error(server):
    base, _ = server
    job = json.loads(request(base + "/api/jobs", data=b"not audio at all")[1])
    for _ in range(50):
        job = json.loads(request(f"{base}/api/jobs/{job['id']}")[1])
        if job["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert job["status"] == "error" and job["error"]


# ---------------------------------------------------------------- 시험 녹음 고르기


@pytest.fixture
def testsets_dir(tmp_path):
    root = tmp_path / "testsets"
    good = root / "ko-2spk"
    good.mkdir(parents=True)
    (good / "audio.wav").write_bytes(wav_bytes(0.5, 16000))
    (good / "meta.json").write_text(
        json.dumps({"name": "ko-2spk", "description": "한국어 2명", "language": "ko", "duration": 0.5,
                    "num_speakers": 2, "license": "CC BY 4.0", "seed": 1}, ensure_ascii=False),
        encoding="utf-8",
    )
    (root / "no-audio").mkdir()
    (root / "no-audio" / "meta.json").write_text("{}", encoding="utf-8")
    (root / "broken").mkdir()
    (root / "broken" / "audio.wav").write_bytes(b"x")
    (root / "broken" / "meta.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "secret.wav").write_bytes(b"secret")
    return root


@pytest.fixture
def testsets_server(testsets_dir):
    app = App(FakePipeline(), {"device": "cpu", "model_dir": "/x", "models": {}}, testsets_dir)
    app.preload()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_lists_only_complete_testsets(testsets_server):
    status, body = request(testsets_server + "/api/testsets")
    assert status == 200
    sets = json.loads(body)["testsets"]
    assert [t["name"] for t in sets] == ["ko-2spk"]  # 오디오 없는 세트, 깨진 meta.json은 빠진다
    assert sets[0]["language"] == "ko" and sets[0]["num_speakers"] == 2
    assert "seed" not in sets[0]  # 화면에 필요한 항목만 보낸다


def test_serves_testset_audio(testsets_server, testsets_dir):
    status, body = request(testsets_server + "/api/testsets/ko-2spk/audio.wav")
    assert status == 200 and body == (testsets_dir / "ko-2spk" / "audio.wav").read_bytes()


@pytest.mark.parametrize("name", ["no-audio", "unknown", "..", "..%2F..%2Fsecret", "%2E%2E"])
def test_rejects_unknown_or_traversal_testset(testsets_server, name):
    status, body = request(f"{testsets_server}/api/testsets/{name}/audio.wav")
    assert status == 404 and b"secret" not in body


def test_without_testsets_dir_list_is_empty(server):
    base, _ = server
    status, body = request(base + "/api/testsets")
    assert status == 200 and json.loads(body) == {"testsets": []}


def test_resolve_testsets_dir(tmp_path, monkeypatch):
    from wav2txt.ui.server import TESTSETS_ENV, resolve_testsets_dir

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(TESTSETS_ENV, raising=False)
    assert resolve_testsets_dir(None) is None  # ./samples/testsets가 없으면 기능을 끈다
    (tmp_path / "samples" / "testsets").mkdir(parents=True)
    assert resolve_testsets_dir(None) == tmp_path / "samples" / "testsets"
    monkeypatch.setenv(TESTSETS_ENV, str(tmp_path / "env"))
    assert resolve_testsets_dir(None) == tmp_path / "env"
    assert resolve_testsets_dir(str(tmp_path / "cli")) == tmp_path / "cli"


def test_speech_spans_follow_transcript_words():
    a1, a2, a3 = Word("하나", 0.0, 0.4), Word("둘", 0.7, 1.0), Word("셋", 2.0, 2.3)  # 0.3초 쉼은 잇고 1초 쉼은 끊음
    b1 = Word("네", 2.5, 2.7)
    utts = [Utterance("A", 0.0, 2.3, "하나 둘 셋", (a1, a2, a3)), Utterance("B", 2.5, 2.7, "네", (b1,))]
    assert speech_spans(utts) == [
        {"speaker": "A", "start": 0.0, "end": 1.0},
        {"speaker": "A", "start": 2.0, "end": 2.3},
        {"speaker": "B", "start": 2.5, "end": 2.7},  # 쉼이 짧아도 화자가 바뀌면 새 막대
    ]


def test_result_json_carries_overlap_speakers():
    from wav2txt.pipeline import Result
    from wav2txt.ui.server import result_to_json

    utts = [Utterance("화자1", 0.0, 5.0, "말", overlap=("화자2",)), Utterance("화자2", 6.0, 7.0, "네")]
    data = result_to_json(Result(utts, [], [], 7.0))
    assert [u["overlap"] for u in data["utterances"]] == [["화자2"], []]
    assert "(동시 발화: 화자2)" in data["txt"]


def test_result_json_carries_call_roles():
    from wav2txt.pipeline import Result
    from wav2txt.ui.server import result_to_json

    said = ["여보세요?", "네, 맑은샘 고객센터입니다. 무엇을 도와드릴까요?", "물이 안 나와요.", "네, 고객님. 접수해 드리겠습니다."]
    utts = [Utterance(f"화자{i % 2 + 1}", i, i + 1.0, text) for i, text in enumerate(said)]
    data = result_to_json(Result(utts, [], [], 4.0))
    assert data["roles"] == {"화자1": "고객", "화자2": "상담원"}
    assert data["speakers"] == ["화자1", "화자2"]  # 이름은 화면이 바꾼다. 되돌릴 수 있게 원래 이름을 보낸다
    assert result_to_json(Result(utts[:1], [], [], 1.0))["roles"] == {}


def test_speech_spans_without_word_times_use_utterance():
    assert speech_spans([Utterance("A", 1.0, 2.0, "텍스트")]) == [{"speaker": "A", "start": 1.0, "end": 2.0}]


# ---------- 마이크 실시간 받아쓰기 ----------
def speech_bytes(rate=16000) -> bytes:
    """조용함 0.5초 + 소리 1초 + 조용함 1초 (float32 little-endian)."""
    t = np.arange(rate) / rate
    tone = 0.1 * np.sin(2 * np.pi * 220 * t)
    audio = np.concatenate([np.zeros(rate // 2), tone, np.zeros(rate)]).astype("<f4")
    return audio.tobytes()


def wait_job(base, job_id):
    for _ in range(50):
        job = json.loads(request(f"{base}/api/jobs/{job_id}")[1])
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("작업이 끝나지 않았습니다")


def test_live_roundtrip(server):
    base, pipeline = server
    status, body = request(base + "/api/live?language=en&num_speakers=3", data=b"")
    assert status == 201
    live_id = json.loads(body)["id"]

    status, body = request(f"{base}/api/live/{live_id}/audio?rate=16000", data=speech_bytes())
    assert status == 200
    reply = json.loads(body)
    assert reply["duration"] == 2.5
    assert len(reply["lines"]) == 1 and reply["lines"][0]["text"] == "안녕하세요."
    assert reply["lines"][0]["start"] == pytest.approx(0.5)  # 조각 시작(0.5초 - 앞 여유 0.3초) + 단어 시간(0.3초)
    assert pipeline.chunks[0][1].language == "en"

    status, body = request(f"{base}/api/live/{live_id}/finish", data=b"")
    assert status == 202
    job = wait_job(base, json.loads(body)["id"])
    assert job["status"] == "done", job["error"]
    assert job["filename"] == "마이크 녹음"
    assert job["result"]["utterances"][0]["text"] == "안녕하세요."
    samples, words, options, timings = pipeline.attributed[0]
    assert samples == 40000 and len(words) == 1 and options.num_speakers == 3 and "transcribe" in timings

    # 녹음 WAV는 서버가 준다 (16kHz mono 16bit). 받다가 연결이 끊기면 다시 받을 수 있다
    for _ in range(2):
        status, body = request(f"{base}/api/jobs/{job['id']}/recording.wav")
        assert status == 200
        rate, data = wavfile.read(io.BytesIO(body))
        assert rate == 16000 and data.dtype == np.int16 and len(data) == 40000

    # 끝난 녹음에는 더 보낼 수 없다
    assert request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())[0] == 404
    # 답이 전달되지 않아 화면이 다시 물으면 같은 작업을 알려 준다 (전에는 404라 끝난 대본과 녹음을 받을 길이 없었다)
    status, body = request(f"{base}/api/live/{live_id}/finish", data=b"")
    assert status == 202 and json.loads(body)["id"] == job["id"]
    assert len(pipeline.attributed) == 1
    assert request(f"{base}/api/live/nope/finish", data=b"")[0] == 404


def test_live_resamples_other_rates(server):
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    reply = json.loads(request(f"{base}/api/live/{live_id}/audio?rate=48000", data=speech_bytes(48000))[1])
    assert reply["duration"] == 2.5 and len(reply["lines"]) == 1


@pytest.mark.parametrize("rate", [16000, 48000])
def test_live_audio_sent_again_is_stored_once(server, rate):
    # 서버는 받았는데 답이 전달되지 않으면, 화면은 못 받은 줄 알고 같은 소리를 뒤에 쌓인 소리와 함께 다시 보낸다
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    first, more = speech_bytes(rate), speech_bytes(rate)
    url = f"{base}/api/live/{live_id}/audio?rate={rate}"
    lost = json.loads(request(f"{url}&from=0&lines=0", data=first)[1])
    again = json.loads(request(f"{url}&from=0&lines=0", data=first)[1])
    assert again["duration"] == 2.5 and again["lines"] == lost["lines"] and len(pipeline.chunks) == 1  # 못 받은 줄도 다시 온다
    both = json.loads(request(f"{url}&from=0&lines=1", data=first + more)[1])
    assert both["duration"] == 5.0 and len(both["lines"]) == 1 and both["lines"][0]["start"] > 2.5
    new = json.loads(request(f"{url}&from={2 * len(first) // 4}&lines=2", data=more)[1])
    assert new["duration"] == 7.5 and len(new["lines"]) == 1
    for bad in ("from=-1", "lines=-1", "from=x"):
        assert request(f"{url}&{bad}", data=first)[0] == 400


@pytest.mark.parametrize("outcome", ["cancelled", "error"])
def test_last_live_lines_survive_when_speakers_are_not_attached(server, monkeypatch, outcome):
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    unfinished = speech_bytes()[: 4 * 28000]  # 말하다 바로 끝냄: 마지막 말은 녹음을 마칠 때 받아쓴다
    assert json.loads(request(f"{base}/api/live/{live_id}/audio", data=unfinished)[1])["lines"] == []

    def attribute(*args, **kwargs):
        raise JobCancelled if outcome == "cancelled" else RuntimeError("boom")

    monkeypatch.setattr(pipeline, "attribute", attribute)
    job = wait_job(base, json.loads(request(f"{base}/api/live/{live_id}/finish", data=b"")[1])["id"])
    assert job["status"] == outcome and [line["text"] for line in job["lines"]] == ["안녕하세요."]


def test_live_rejects_bad_input(server):
    base, _ = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    assert request(f"{base}/api/live/{live_id}/audio", data=b"abc")[0] == 400  # float32 배수가 아님
    assert request(f"{base}/api/live/{live_id}/audio", data=np.array([np.nan], "<f4").tobytes())[0] == 400
    assert request(f"{base}/api/live/{live_id}/audio?rate=10", data=speech_bytes())[0] == 400
    assert request(f"{base}/api/live/{live_id}/audio?rate=x", data=speech_bytes())[0] == 400
    assert request(f"{base}/api/live/nope/audio", data=speech_bytes())[0] == 404
    assert request(f"{base}/api/live/{live_id}/other", data=b"")[0] == 404
    assert request(base + "/api/live?num_speakers=0", data=b"")[0] == 400


def test_live_needs_ready_model():
    app = App(FakePipeline(), {})
    with pytest.raises(ValueError):
        app.start_live({})


def test_only_recent_live_sessions_are_kept(server):
    base, _ = server
    ids = [json.loads(request(base + "/api/live", data=b"")[1])["id"] for _ in range(3)]
    assert request(f"{base}/api/live/{ids[0]}/audio", data=speech_bytes())[0] == 404
    assert request(f"{base}/api/live/{ids[2]}/audio", data=speech_bytes())[0] == 200


def test_recording_in_use_is_kept_when_others_were_abandoned(server):
    base, _ = server

    def start():
        return json.loads(request(base + "/api/live", data=b"")[1])["id"]

    recording, abandoned = start(), start()  # 다른 탭에서 녹음을 켰다가 창을 닫았다
    assert request(f"{base}/api/live/{recording}/audio", data=speech_bytes())[0] == 200
    start()
    assert request(f"{base}/api/live/{recording}/audio", data=speech_bytes())[0] == 200
    assert request(f"{base}/api/live/{abandoned}/audio", data=speech_bytes())[0] == 404


def test_two_recordings_that_end_together_both_keep_their_sound(server):
    base, _ = server
    ids = [json.loads(request(base + "/api/live", data=b"")[1])["id"] for _ in range(2)]
    for live_id in ids:
        assert request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())[0] == 200
    jobs = [json.loads(request(f"{base}/api/live/{live_id}/finish", data=b"")[1])["id"] for live_id in ids]
    for job_id in jobs:
        assert wait_job(base, job_id)["status"] == "done"
    assert [request(f"{base}/api/jobs/{job_id}/recording.wav")[0] for job_id in jobs] == [200, 200]


def test_live_chunk_failure_is_reported_without_losing_audio(server):
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    pipeline.fail_next_chunk = True
    status, body = request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())
    assert status == 200  # 실패를 알리되 연결은 정상으로 끝낸다(브라우저가 같은 소리를 다시 보내지 않게)
    reply = json.loads(body)
    assert reply["lines"] == [] and "MPS out of memory" in reply["errors"][0] and reply["duration"] == 2.5
    reply = json.loads(request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())[1])
    assert len(reply["lines"]) == 1 and reply["errors"] == [] and reply["duration"] == 5.0
    job = wait_job(base, json.loads(request(f"{base}/api/live/{live_id}/finish", data=b"")[1])["id"])
    assert job["status"] == "done"
    (warning,) = job["result"]["warnings"]
    assert "받아쓰기에 실패한 조각 1개" in warning and "MPS out of memory" in warning


def test_diarization_failure_is_a_finished_job_with_a_warning(server, monkeypatch):
    base, pipeline = server
    word = Word("안녕하세요", 0.1, 0.6)
    result = Result([Utterance("화자 미확인", 0.1, 0.6, "안녕하세요", (word,))], [word], [], 1.0, warnings=["화자 구분 없이 남깁니다"])
    monkeypatch.setattr(pipeline, "run", lambda audio, options, progress=None: result)
    created = json.loads(request(base + "/api/jobs", data=wav_bytes())[1])
    job = wait_job(base, created["id"])
    assert job["status"] == "done" and job["result"]["warnings"] == ["화자 구분 없이 남깁니다"]
    assert "안녕하세요" in job["result"]["txt"]
    again = json.loads(request(f"{base}/api/jobs/{job['id']}/terms", data=b"")[1])  # 사전을 다시 적용해도 경고는 남는다
    assert again["result"]["warnings"] == ["화자 구분 없이 남깁니다"]


def test_live_warnings_keep_both_causes(server, monkeypatch):
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    pipeline.fail_next_chunk = True
    request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())
    failed = Result([], [], [], 1.0, warnings=["화자 구분 없이 남깁니다"])
    monkeypatch.setattr(pipeline, "attribute", lambda *args, **kwargs: failed)
    job = wait_job(base, json.loads(request(f"{base}/api/live/{live_id}/finish", data=b"")[1])["id"])
    first, second = job["result"]["warnings"]
    assert first == "화자 구분 없이 남깁니다" and "받아쓰기에 실패한 조각 1개" in second


def test_live_unexpected_error_still_answers(server, monkeypatch):
    base, _ = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    # 핸들러 안의 예상 못 한 오류도 응답 없이 끊지 않고 500 JSON으로 답한다
    from wav2txt.ui import server as server_module

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(server_module.App, "live_audio", boom)
    status, body = request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())
    assert status == 500 and "boom" in json.loads(body)["error"]


def convert(base, seconds=1.0):
    job = json.loads(request(base + "/api/jobs", data=wav_bytes(seconds))[1])
    return wait_job(base, job["id"])


def test_sound_of_a_converted_file_can_be_fetched_again(server):
    # 새로 고친 화면에는 고른 파일이 없다. 서버가 들고 있는 소리로 다시 듣는다
    base, _ = server
    job = convert(base, 1.0)
    status, body = request(f"{base}/api/jobs/{job['id']}/recording.wav")
    rate, samples = wavfile.read(io.BytesIO(body))
    assert (status, rate, len(samples)) == (200, 16000, 16000)
    assert request(f"{base}/api/jobs/nope/recording.wav")[0] == 404


def test_only_the_newest_sounds_are_kept_within_the_limit(server, monkeypatch):
    monkeypatch.setattr("wav2txt.ui.server.MAX_FILE_AUDIO_BYTES", 16000 * 2 * 3)  # 3초
    base, _ = server
    jobs = [convert(base, seconds)["id"] for seconds in (1.0, 1.5, 1.0, 9.0)]
    kept = [request(f"{base}/api/jobs/{job_id}/recording.wav")[0] for job_id in jobs]
    assert kept == [404, 404, 404, 200]  # 마지막 것은 혼자서 한도를 넘어도 둔다


def test_typed_names_are_kept_with_the_job(server):
    base, _ = server
    job = convert(base)
    assert job["names"] == {} and job["kind"] == "file"
    url = f"{base}/api/jobs/{job['id']}/names"
    status, body = request(url, data=json.dumps({"화자1": "박 선생님"}).encode())
    assert status == 200 and json.loads(body)["names"] == {"화자1": "박 선생님"}
    assert json.loads(request(f"{base}/api/jobs/{job['id']}")[1])["names"] == {"화자1": "박 선생님"}
    for bad in (b"[]", b"{", b'{"a": 1}', b"\xff", json.dumps({"화자1": "가" * 31}).encode()):
        assert request(url, data=bad)[0] == 400
    assert request(f"{base}/api/jobs/nope/names", data=b"{}")[0] == 404
    assert request(url, data=b"{}", headers={"Origin": "http://evil.example"})[0] == 403


def test_recent_jobs_are_told_only_to_those_who_know_their_ids(server):
    # 네트워크에 연 서버에서 남의 작업이 보이지 않게, 번호를 아는 작업만 답한다
    base, _ = server
    first, second = convert(base, 1.0), convert(base, 2.0)
    request(f"{base}/api/jobs/{first['id']}/names", data=json.dumps({"화자1": "박 선생님"}).encode())
    status, body = request(f"{base}/api/jobs?ids={second['id']},nope,{first['id']}")
    jobs = json.loads(body)["jobs"]
    assert status == 200 and [j["id"] for j in jobs] == [second["id"], first["id"]]
    assert [j["fixed"] for j in jobs] == [False, True]
    assert jobs[0]["duration"] == 2.0 and jobs[0]["speakers"] == len(second["result"]["speakers"])
    assert abs(jobs[0]["created"] - time.time()) < 60 and "result" not in jobs[0]
    for query in ("", "?ids=", "?ids=nope"):
        assert json.loads(request(f"{base}/api/jobs{query}")[1]) == {"jobs": []}


def test_regular_checks_do_not_fill_the_log(server, capfd):
    base, _ = server
    for path in ("/api/info", "/api/jobs?ids=nope", "/api/terms"):
        request(base + path)
    log = capfd.readouterr().err
    assert "/api/terms" in log and "/api/info" not in log and "/api/jobs" not in log


def fix(base, job_id, line, parts, **kwargs):
    status, body = request(f"{base}/api/jobs/{job_id}/lines", data=json.dumps({"line": line, "parts": parts}).encode(), **kwargs)
    return status, json.loads(body)


def test_a_fixed_line_changes_the_transcript_the_txt_and_the_timeline(server):
    base, _ = server
    job = convert(base)
    assert job["result"]["edits"] == {} and [u["line"] for u in job["result"]["utterances"]] == [0, 1]
    status, job = fix(base, job["id"], 1, [{"speaker": "화자1", "text": "네, 맞아요."}])
    result = job["result"]
    assert status == 200 and result["edits"] == {"1": [{"speaker": "화자1", "text": "네, 맞아요."}]}
    assert result["txt"].splitlines()[1].endswith("화자1: 네, 맞아요.")
    assert result["speakers"] == ["화자1"] and {s["speaker"] for s in result["spans"]} == {"화자1"}
    assert json.loads(request(f"{base}/api/jobs/{job['id']}")[1])["result"] == result
    # 나누고, 지우고, 되돌린다
    result = fix(base, job["id"], 0, [{"speaker": "화자1", "text": "안녕"}, {"speaker": "화자3", "text": "하세요"}])[1]["result"]
    assert [(u["line"], u["part"], u["speaker"]) for u in result["utterances"]] == [(0, 0, "화자1"), (0, 1, "화자3"), (1, 0, "화자1")]
    assert result["speakers"] == ["화자1", "화자3"]
    result = fix(base, job["id"], 0, [{"speaker": "화자1", "text": ""}])[1]["result"]
    assert len(result["txt"].splitlines()) == 1 and result["utterances"][0]["text"] == ""
    fix(base, job["id"], 0, None)
    # 받아쓴 것과 같아지면 고친 줄이 아니다
    assert fix(base, job["id"], 1, [{"speaker": "화자2", "text": None}])[1]["result"] == convert(base)["result"]


def test_a_bad_fix_is_refused(server):
    base, pipeline = server
    job = convert(base)
    for line, parts in ((2, None), (-1, None), ("0", None), (True, None), (0, []), (0, [{"speaker": "아무개", "text": "네"}])):
        assert fix(base, job["id"], line, parts)[0] == 400
    assert request(f"{base}/api/jobs/{job['id']}/lines", data=b"[]")[0] == 400
    assert fix(base, "nope", 0, None)[0] == 404
    assert fix(base, job["id"], 0, None, headers={"Origin": "http://evil.example"})[0] == 403
    pipeline.gate = threading.Event()
    try:
        waiting = json.loads(request(base + "/api/jobs", data=wav_bytes(1.0))[1])
        assert fix(base, waiting["id"], 0, None)[0] == 400  # 아직 대본이 없다
    finally:
        pipeline.gate.set()


@pytest.fixture
def references_server(tmp_path):
    servers = []

    def start(folder=tmp_path / "calls", **kwargs):
        app = App(FakePipeline(), {}, references_dir=folder)
        app.preload()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, **kwargs))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}", app

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def test_a_corrected_transcript_is_saved_as_a_reference(references_server, tmp_path):
    base, app = references_server()
    assert json.loads(request(base + "/api/info")[1])["references"] is True
    job = convert(base)
    fix(base, job["id"], 1, [{"speaker": "화자1", "text": "네, 맞아요."}])
    url = f"{base}/api/jobs/{job['id']}/reference"
    status, body = request(url, data=b"")
    saved = tmp_path / "calls" / json.loads(body)["name"]
    assert status == 200 and (saved / "reference.txt").read_text(encoding="utf-8").splitlines()[1] == "화자1: 네, 맞아요."
    assert wavfile.read(saved / "audio.wav")[0] == 16000
    again = convert(base)  # 같은 녹음을 다시 변환했다
    url = f"{base}/api/jobs/{again['id']}/reference"
    assert request(url, data=b"")[0] == 409
    assert request(url + "?replace=on", data=b"")[0] == 200
    assert request(url, data=b"", headers={"Origin": "http://evil.example"})[0] == 403
    assert request(f"{base}/api/jobs/nope/reference", data=b"")[0] == 404
    app.file_audio_kept.clear()
    status, body = request(url, data=b"")
    assert status == 400 and "녹음이 서버에 남아 있지 않" in json.loads(body)["error"]


@pytest.mark.parametrize("options", [{"folder": None}, {"allowed_hosts": None}])
def test_references_are_saved_only_when_asked_for_on_this_computer(references_server, tmp_path, options):
    base, _ = references_server(**options)  # 옵션 없이 켰거나, 네트워크에 열었다
    assert json.loads(request(base + "/api/info")[1])["references"] is False
    job = convert(base)
    assert request(f"{base}/api/jobs/{job['id']}/reference", data=b"")[0] == 403
    assert not (tmp_path / "calls").exists()


# ---------- 다른 사이트에서 온 요청 막기 ----------
def test_rejects_foreign_host(server):
    base, _ = server
    port = base.rsplit(":", 1)[1]
    assert request(base + "/api/info", headers={"Host": f"evil.example:{port}"})[0] == 403  # DNS 리바인딩
    assert request(base + "/api/info", headers={"Host": f"localhost:{port}"})[0] == 200
    assert request(base + "/api/info", headers={"Host": f"[::1]:{port}"})[0] == 200


def test_rejects_cross_site_posts(server):
    base, pipeline = server
    status, body = request(base + "/api/jobs", data=wav_bytes(1.0), headers={"Origin": "https://evil.example"})
    assert status == 403 and pipeline.calls == []
    assert request(base + "/api/live", data=b"", headers={"Origin": "null"})[0] == 403
    host = base.split("//", 1)[1]
    assert request(base + "/api/live", data=b"", headers={"Origin": f"http://{host}"})[0] == 201  # 같은 사이트
    assert request(base + "/api/live", data=b"")[0] == 201  # Origin 없음(명령줄 도구 등)


def test_network_mode_accepts_other_host_names_but_not_cross_site_posts():
    app = App(FakePipeline(), {})
    app.preload()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, allowed_hosts=None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        assert request(base + "/api/info", headers={"Host": f"192.168.0.5:{httpd.server_port}"})[0] == 200
        assert request(base + "/api/live", data=b"", headers={"Origin": "https://evil.example"})[0] == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_rejects_min_greater_than_max(server):
    base, pipeline = server
    status, body = request(base + "/api/jobs?min_speakers=3&max_speakers=2", data=wav_bytes(1.0))
    assert status == 400 and "최대 화자 수" in json.loads(body)["error"] and pipeline.calls == []


def test_upload_is_streamed_to_a_temp_file_that_is_removed(server, monkeypatch):
    import tempfile

    base, pipeline = server
    made = []
    real = tempfile.mkdtemp

    def spy(*args, **kwargs):
        made.append(Path(real(*args, **kwargs)))
        return str(made[-1])

    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    status, body = request(base + "/api/jobs", data=wav_bytes(2.0), headers={"X-Filename": quote("회의 녹음.WAV")})  # 화면처럼 이름을 인코딩해 보낸다
    assert status == 202
    job = wait_job(base, json.loads(body)["id"])
    assert job["status"] == "done" and job["filename"] == "회의 녹음.WAV"
    assert len(made) == 1 and not made[0].exists()  # 변환이 끝나면 임시 파일을 지운다
    # 잘못된 옵션으로 거절할 때도 지운다
    status, _ = request(base + "/api/jobs?num_speakers=abc", data=wav_bytes(1.0))
    assert status == 400 and len(made) == 2 and not made[1].exists()


@pytest.mark.parametrize("fail", ["mkdtemp", "write"])
def test_full_disk_during_upload_is_reported(fail, server, monkeypatch, tmp_path):
    # 답 없이 끊겨 화면에는 '서버에 연결하지 못했습니다'로 보였다
    import errno
    import tempfile

    from wav2txt.ui import server as ui

    base, pipeline = server
    full = OSError(errno.ENOSPC, "No space left on device")
    made = []

    class Full:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def write(self, _): raise full

    def mkdtemp(**_):
        if fail == "mkdtemp":
            raise full
        made.append(tmp_path / "upload")
        made[-1].mkdir()
        return str(made[-1])

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    if fail == "write":
        monkeypatch.setattr(ui, "open", lambda *_: Full(), raising=False)
    status, body = request(base + "/api/jobs", data=wav_bytes(1.0))
    assert status == 507 and "No space left" in json.loads(body)["error"]
    assert not any(folder.exists() for folder in made) and not pipeline.calls


def test_speaker_count_must_be_a_whole_number(server):
    status, body = request(server[0] + "/api/jobs?num_speakers=2.5", data=wav_bytes(1.0))
    assert status == 400 and "화자 수" in json.loads(body)["error"]


def test_failed_job_has_its_reason_when_the_status_changes():
    from wav2txt.ui.server import Job

    seen = []

    class Watched(Job):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "status" and value == "error":
                seen.append(self.error)  # 화면은 상태가 바뀐 순간에 물어볼 수 있다

    App(FakePipeline(), {})._finish(Watched(id="1", filename="a", options={}), lambda: 1 / 0)
    assert seen == ["ZeroDivisionError: division by zero"]


# ---------- 긴 작업 취소 · 대기 ----------
def submit_job(base, seconds=1.0):
    status, body = request(base + "/api/jobs", data=wav_bytes(seconds))
    return status, json.loads(body)


def wait_status(base, job_id, wanted):
    for _ in range(100):
        job = json.loads(request(f"{base}/api/jobs/{job_id}")[1])
        if job["status"] == wanted:
            return job
        time.sleep(0.02)
    raise AssertionError(f"{wanted} 상태가 되지 않았습니다: {job['status']} / {job['stage']}")


def test_cancel_running_and_waiting_jobs(server, monkeypatch):
    base, pipeline = server
    pipeline.gate = threading.Event()
    loads = []
    import wav2txt.audio as audio_module

    real_load = audio_module.load_audio
    monkeypatch.setattr(audio_module, "load_audio", lambda path: loads.append(path) or real_load(path))
    _, running = submit_job(base)
    _, waiting = submit_job(base, seconds=2.0)
    wait_status(base, running["id"], "running")
    time.sleep(0.1)
    assert len(loads) == 1  # 기다리는 작업은 아직 소리를 읽지 않는다(임시 파일로만 둔다)

    status, body = request(f"{base}/api/jobs/{waiting['id']}/cancel", data=b"")
    assert status == 202
    assert wait_status(base, waiting["id"], "cancelled")["stage"] == "취소됨"
    request(f"{base}/api/jobs/{running['id']}/cancel", data=b"")
    job = wait_status(base, running["id"], "cancelled")  # 도는 작업은 다음 진행 알림에서 멈춘다
    assert job["result"] is None
    assert len(loads) == 1 and len(pipeline.calls) == 1  # 취소한 대기 작업은 읽지도 돌리지도 않았다

    pipeline.gate.set()  # 취소 뒤에도 다음 작업은 정상으로 돈다
    _, again = submit_job(base)
    assert wait_job(base, again["id"])["status"] == "done"
    assert request(f"{base}/api/jobs/nope/cancel", data=b"")[0] == 404


def test_too_many_waiting_jobs_are_refused(server):
    from wav2txt.ui.server import MAX_PENDING_JOBS

    base, pipeline = server
    pipeline.gate = threading.Event()
    jobs = [submit_job(base)[1] for _ in range(MAX_PENDING_JOBS)]
    status, body = submit_job(base)
    assert status == 429 and "기다리는 작업" in body["error"]
    request(f"{base}/api/jobs/{jobs[-1]['id']}/cancel", data=b"")
    wait_status(base, jobs[-1]["id"], "cancelled")
    status, extra = submit_job(base)  # 하나를 취소하면 다시 받는다
    assert status == 202
    pipeline.gate.set()
    for job in jobs[:-1] + [extra]:
        assert wait_job(base, job["id"])["status"] == "done"


def test_old_records_never_drop_a_waiting_job():
    from wav2txt.pipeline import Options
    from wav2txt.ui.server import MAX_JOBS_KEPT

    app = App(FakePipeline(), {})
    first = app._new_job("a.wav", Options())  # 기다리는 작업
    for _ in range(MAX_JOBS_KEPT + 5):
        app._new_job("b.wav", Options()).status = "done"
    assert first.id in app.jobs and len(app.jobs) == MAX_JOBS_KEPT  # 가장 오래됐어도 기다리는 작업은 남는다


# ---------------------------------------------------------------- 용어 사전


@pytest.fixture
def terms_server(tmp_path):
    from wav2txt.terms import TermsStore

    path = tmp_path / "terms.txt"
    path.write_text("# 주석\nS2B = 에스투비\n", encoding="utf-8")
    servers = []

    def start(**kwargs):
        app = App(FakePipeline(), {}, None, TermsStore(path))
        app.preload()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, **kwargs))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}", path

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def save_terms(base, version, *entries, headers=None):
    body = {"version": version, "entries": [{"canonical": c, "variants": v} for c, v in entries]}
    status, data = request(base + "/api/terms", data=json.dumps(body).encode(), headers=headers)
    return status, json.loads(data)


def test_saved_terms_are_applied_to_a_finished_job(terms_server):
    base, path = terms_server()
    job = wait_job(base, submit_job(base)[1]["id"])
    assert [u["text"] for u in job["result"]["utterances"]] == ["안녕하세요", "네"]
    state = json.loads(request(base + "/api/terms")[1])
    assert state["editable"] and state["count"] == 1 and state["path"] == str(path)
    status, saved = save_terms(base, state["version"], ("S2B", ["에스투비"]), ("반갑습니다", ["안녕하세"]))
    assert status == 200 and saved["count"] == 2 and saved["version"] != state["version"]
    status, body = request(f"{base}/api/jobs/{job['id']}/terms", data=b"")
    again = json.loads(body)
    assert status == 200 and again["result"]["utterances"][0]["text"] == "반갑습니다요"
    assert again["result"]["txt"].splitlines()[0].endswith("반갑습니다요")
    status, _ = save_terms(base, saved["version"], ("S2B", ["에스투비"]))  # 지우면 처음 받아쓴 말로 돌아온다
    again = json.loads(request(f"{base}/api/jobs/{job['id']}/terms", data=b"")[1])
    assert status == 200 and again["result"]["utterances"][0]["text"] == "안녕하세요"
    assert request(base + "/api/jobs/nope/terms", data=b"")[0] == 404


def test_terms_count_is_the_number_of_listed_terms(terms_server):
    # 화면의 "용어 사전 N개"는 사전 창에 보이는 줄 수와 같아야 한다 (틀린 표기 수가 아니라)
    base, path = terms_server()
    state = json.loads(request(base + "/api/terms")[1])
    status, saved = save_terms(base, state["version"], ("S2B", ["에스투비", "예스투비", "유스투비"]), ("수의계약", ["수위 계약"]))
    assert status == 200 and len(saved["entries"]) == 2 and saved["count"] == 2
    assert json.loads(request(base + "/api/info")[1])["terms"] == 2


def test_a_very_large_dictionary_can_be_saved_from_the_page(terms_server):
    # 저장 요청이 1MB를 넘으면 거절해, 항목이 1만 개쯤 되는 사전은 화면에서 한 줄도 고칠 수 없었다
    base, path = terms_server()
    version = json.loads(request(base + "/api/terms")[1])["version"]
    entries = [(f"바른말{i:05d}", [f"틀린말{i:05d}가", f"틀린 말{i:05d}나"]) for i in range(20000)]
    body = json.dumps({"version": version, "entries": [{"canonical": c, "variants": v} for c, v in entries]}).encode()
    assert len(body) > 2 * 1024**2
    started = time.perf_counter()
    status, saved = save_terms(base, version, *entries)
    assert status == 200 and saved["count"] == 20000
    assert time.perf_counter() - started < 10  # 읽기가 느리던 때는 항목 5,000개를 읽는 데 20초가 걸렸다
    assert path.read_text(encoding="utf-8").count("\n") == 20001  # 주석 한 줄 + 항목들


def test_terms_apply_to_live_lines(terms_server):
    base, path = terms_server()
    path.write_text("반갑습니다 = 안녕하세요\n", encoding="utf-8")  # 서버를 다시 켜지 않아도 바뀐 파일을 쓴다
    live = json.loads(request(base + "/api/live?language=ko", data=b"")[1])
    status, body = request(f"{base}/api/live/{live['id']}/audio?rate=16000", data=speech_bytes())
    assert status == 200 and [line["text"] for line in json.loads(body)["lines"]] == ["반갑습니다."]


def test_a_job_can_be_converted_without_the_dictionary_and_switched_later(terms_server):
    base, path = terms_server()
    path.write_text("반갑습니다 = 안녕하세요\n", encoding="utf-8")
    status, body = request(base + "/api/jobs?terms=off", data=wav_bytes(), headers={"X-Filename": "a.wav"})
    job = wait_job(base, json.loads(body)["id"])
    assert status == 202 and job["terms"] is False
    assert job["result"]["utterances"][0]["text"] == "안녕하세요"

    def switch(query):
        status, body = request(f"{base}/api/jobs/{job['id']}/terms{query}", data=b"")
        assert status == 200
        again = json.loads(body)
        return again["terms"], again["result"]["utterances"][0]["text"], "반갑습니다" in again["result"]["txt"]

    assert switch("?terms=on") == (True, "반갑습니다", True)  # 다시 변환하지 않고 켜고 끈다
    assert switch("?terms=off") == (False, "안녕하세요", False)
    assert switch("") == (False, "안녕하세요", False)  # 고르지 않으면 그 작업에서 고른 대로 둔다
    assert request(f"{base}/api/jobs/{job['id']}/terms?terms=maybe", data=b"")[0] == 400
    assert request(base + "/api/jobs?terms=maybe", data=wav_bytes(), headers={"X-Filename": "a.wav"})[0] == 400


def test_fixed_lines_outlive_the_dictionary_switch(terms_server):
    base, path = terms_server()
    path.write_text("반갑습니다 = 안녕하세요\n예 = 네\n", encoding="utf-8")
    job = convert(base)

    def lines(job):
        return [(u["speaker"], u["text"]) for u in job["result"]["utterances"]]

    fix(base, job["id"], 0, [{"speaker": "화자1", "text": "안녕하세요!"}])  # 직접 적은 글자는 사전이 고치지 않는다
    job = fix(base, job["id"], 1, [{"speaker": "화자1", "text": None}])[1]  # 화자만 바꾼 줄은 사전을 따른다
    assert lines(job) == [("화자1", "안녕하세요!"), ("화자1", "예")]
    for switch, text in (("off", "네"), ("on", "예")):
        job = json.loads(request(f"{base}/api/jobs/{job['id']}/terms?terms={switch}", data=b"")[1])
        assert lines(job) == [("화자1", "안녕하세요!"), ("화자1", text)]


def test_live_can_run_without_the_dictionary(terms_server):
    base, path = terms_server()
    path.write_text("반갑습니다 = 안녕하세요\n", encoding="utf-8")
    live = json.loads(request(base + "/api/live?language=ko&terms=off", data=b"")[1])
    status, body = request(f"{base}/api/live/{live['id']}/audio?rate=16000", data=speech_bytes())
    assert status == 200 and [line["text"] for line in json.loads(body)["lines"]] == ["안녕하세요."]
    job = wait_job(base, json.loads(request(f"{base}/api/live/{live['id']}/finish", data=b"")[1])["id"])
    assert job["terms"] is False and "반갑습니다" not in job["result"]["txt"]
    assert request(base + "/api/live?terms=maybe", data=b"")[0] == 400


def test_terms_are_listed_with_their_section(terms_server):
    base, path = terms_server()
    path.write_text("S2B = 에스투비\n# ── 법령 ──────\n지방계약법 = 지방 계약법\n", encoding="utf-8")
    entries = json.loads(request(base + "/api/terms")[1])["entries"]
    assert [(e["canonical"], e["section"]) for e in entries] == [("S2B", ""), ("지방계약법", "법령")]


def test_bad_or_stale_terms_are_refused(terms_server):
    base, path = terms_server()
    before = path.read_text(encoding="utf-8")
    version = json.loads(request(base + "/api/terms")[1])["version"]
    assert save_terms(base, "old", ("S2B", ["예스투비"]))[0] == 409
    status, body = save_terms(base, version, ("S2B", ["비"]))
    assert status == 400 and "한 글자" in body["error"]
    for raw in (b"", b"[]", b'{"entries": [{"canonical": 1, "variants": []}], "version": ""}', b'{"entries": []}'):
        assert request(base + "/api/terms", data=raw)[0] == 400
    assert save_terms(base, version, ("S2B", ["예스투비"]), headers={"Origin": "https://evil.example"})[0] == 403
    assert path.read_text(encoding="utf-8") == before


def test_network_server_hides_and_locks_terms(terms_server):
    base, path = terms_server(allowed_hosts=None)
    before = path.read_text(encoding="utf-8")
    assert json.loads(request(base + "/api/terms")[1]) == {"available": True, "editable": False, "count": 1}
    status, body = save_terms(base, "", ("S2B", ["예스투비"]))
    assert status == 403 and "네트워크" in body["error"]
    assert path.read_text(encoding="utf-8") == before


def test_without_a_dictionary_nothing_is_managed(server):
    base, _ = server
    assert json.loads(request(base + "/api/terms")[1])["available"] is False
    assert save_terms(base, "", ("S2B", ["예스투비"]))[0] == 400


def test_port_in_use_is_explained(monkeypatch, capsys, tmp_path):
    from wav2txt.ui import server as ui

    monkeypatch.setattr(ui, "block_network", lambda: None, raising=False)
    monkeypatch.setattr("wav2txt.offline.block_network", lambda: None)
    monkeypatch.setattr(ui, "find_models", lambda *a: object(), raising=False)
    monkeypatch.setattr("wav2txt.offline.find_models", lambda *a: object())
    busy = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(FakePipeline(), {})))
    try:
        port = busy.server_port
        assert ui.main(["--port", str(port), "--no-browser", "--model-dir", str(tmp_path)]) == 2
    finally:
        busy.server_close()
    assert f"{port}번 포트를 다른 프로그램이" in capsys.readouterr().err


@pytest.mark.parametrize(
    "limit, path, message",
    [("MAX_LIVE_CHUNK_BYTES", "/api/live/{live}/audio", "너무 깁니다"), ("MAX_UPLOAD_BYTES", "/api/jobs", "너무 큽니다"),
     ("MAX_TERMS_BYTES", "/api/terms", "너무 큽니다"), ("MAX_SUMMARY_BYTES", "/api/summary", "너무 깁니다")],
)
def test_too_large_request_still_gets_an_answer(server, monkeypatch, limit, path, message):
    # 본문을 읽지 않고 답하면 연결이 끊겨 브라우저가 까닭을 모른다. 마이크는 연결 실패로 보고 점점 커지는 소리를 끝없이 다시 보냈다
    from wav2txt.ui import server as ui

    base, _ = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    monkeypatch.setattr(ui, limit, 1000)
    status, body = request(base + path.format(live=live_id), data=bytes(20 * 1024**2))
    assert status == 413 and message in json.loads(body)["error"]


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_waiting_uploads_are_removed_when_the_server_stops(sig, monkeypatch, tmp_path):
    import os
    import signal
    import tempfile

    from wav2txt import pipeline as pipeline_module
    from wav2txt.runtime import RuntimeInfo
    from wav2txt.ui import server as ui

    fake = FakePipeline()
    fake.gate, fake.runtime = threading.Event(), RuntimeInfo("x", "x", "cpu", "float32")
    monkeypatch.setattr(ui, "block_network", lambda: None)
    monkeypatch.setattr(ui, "find_models", lambda *a: object())
    monkeypatch.setattr(pipeline_module, "Wav2TxtPipeline", lambda *a, **k: fake)
    uploads = tmp_path / "tmp"
    uploads.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(uploads))
    previous, serve_forever = signal.getsignal(signal.SIGTERM), ThreadingHTTPServer.serve_forever

    def serve(self):  # 서버가 도는 동안 파일 둘을 올리고(하나는 변환 중, 하나는 차례를 기다림) 종료 신호를 받는다
        threading.Thread(target=serve_forever, args=(self,), daemon=True).start()
        base = f"http://127.0.0.1:{self.server_port}"
        for _ in range(2):
            assert request(base + "/api/jobs", data=wav_bytes())[0] == 202
        assert list(uploads.rglob("input*"))
        os.kill(os.getpid(), getattr(signal, sig))
        time.sleep(5)

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", serve)
    try:
        assert ui.main(["--port", "0", "--no-browser", "--model-dir", str(tmp_path), "--terms", "none"]) == 0
        assert not list(uploads.iterdir())
        assert signal.getsignal(signal.SIGTERM) == previous
    finally:
        fake.gate.set()


# ---------------------------------------------------------------- 요약


@pytest.fixture
def summary_server(ollama):
    from wav2txt.summary import Summarizer

    app = App(FakePipeline(), {}, summarizer=Summarizer(ollama.url))
    app.preload()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", ollama
    httpd.shutdown()
    httpd.server_close()


TRANSCRIPT = "[00:00:00 - 00:00:02] 고객: 금요일에 받을게요\n"


def start_summary(base, text=TRANSCRIPT, query="", **kwargs):
    status, body = request(f"{base}/api/summary{query}", data=text.encode("utf-8"), **kwargs)
    return status, json.loads(body)


def wait_summary(base, summary_id, until=lambda s: s["status"] != "running"):
    for _ in range(200):
        summary = json.loads(request(f"{base}/api/summary/{summary_id}")[1])
        if until(summary):
            return summary
        time.sleep(0.02)
    raise AssertionError(summary)


def test_summary_roundtrip(summary_server):
    base, ollama = summary_server
    state = json.loads(request(base + "/api/summary")[1])
    assert state == {"available": True, "model": "qwen3.8:27b-mlx", "models": ["qwen3.8:27b-mlx", "small:latest"], "error": None}
    status, started = start_summary(base, query="?model=small:latest")
    assert status == 202
    done = wait_summary(base, started["id"])
    assert done["status"] == "done" and done["model"] == "small:latest" and "납품은 금요일" in done["text"]
    assert started["source"] is None and done["source"] == TRANSCRIPT  # 새로 고친 화면이 그 뒤로 대본이 바뀌었는지 견준다
    assert ollama.chats[0]["model"] == "small:latest" and "고객: 금요일에 받을게요" in ollama.chats[0]["messages"][-1]["content"]


def test_summary_numbers_missing_from_the_transcript_are_reported(summary_server):
    base, ollama = summary_server
    ollama.gate = threading.Event()
    ollama.parts = ["[주요 내용]\n- 😀 의자 20개를", " 3시에 받고 45,000원을 내기로 함\n"]
    started = start_summary(base, text="[00:00:00 - 00:00:45] 고객: 의자 스무 개 세 시에 받을게요\n")[1]
    assert wait_summary(base, started["id"], until=lambda s: s["text"])["unheard"] == []  # 다 쓴 뒤에 맞춰 본다
    ollama.gate.set()
    done = wait_summary(base, started["id"])
    # 자리는 자바스크립트가 세는 방식(UTF-16)이다. 그림 문자는 두 자리를 차지한다
    units = done["text"].encode("utf-16-le")
    assert [units[start * 2:end * 2].decode("utf-16-le") for start, end in done["unheard"]] == ["45,000"]


def test_summary_text_is_shown_while_it_is_written_and_can_be_stopped(summary_server):
    base, ollama = summary_server
    ollama.gate = threading.Event()
    first = start_summary(base)[1]["id"]
    assert wait_summary(base, first, until=lambda s: s["text"])["status"] == "running"
    second = start_summary(base)[1]["id"]
    status, refused = start_summary(base)  # 창을 여러 개 열고 계속 눌러도 모델에 끝없이 쌓이지 않게
    assert status == 429 and "요약" in refused["error"]
    for summary_id in (first, second):
        assert request(f"{base}/api/summary/{summary_id}/cancel", data=b"")[0] == 202
        assert wait_summary(base, summary_id)["status"] == "cancelled"
    assert ollama.hung_up.wait(3)
    assert start_summary(base)[0] == 202


def test_summary_problems_are_explained(summary_server):
    base, ollama = summary_server
    failed = wait_summary(base, start_summary(base, query="?model=big:cloud")[1]["id"])
    assert failed["status"] == "error" and "인터넷" in failed["error"] and ollama.chats == []
    assert start_summary(base, text=" ")[0] == 400
    assert request(base + "/api/summary", data=b"\xff\xfe")[0] == 400
    assert request(base + "/api/summary/nope")[0] == 404
    assert request(base + "/api/summary/nope/cancel", data=b"")[0] == 404
    assert start_summary(base, headers={"Origin": "http://evil.example"})[0] == 403  # 다른 사이트가 모델을 몰래 돌리지 못하게
    ollama.close()
    state = json.loads(request(base + "/api/summary")[1])
    assert state["available"] and state["models"] == [] and "Ollama를 켠 뒤" in state["error"]


def test_server_without_a_summarizer_offers_none(server):
    base, _ = server
    assert json.loads(request(base + "/api/summary")[1])["available"] is False
    assert start_summary(base)[0] == 400


def test_wrong_ollama_address_stops_the_server_before_loading(monkeypatch, capsys, tmp_path):
    from wav2txt.ui import server as ui

    monkeypatch.setattr(ui, "block_network", lambda: None)
    monkeypatch.setattr(ui, "find_models", lambda *a: object())
    assert ui.main(["--ollama-url", "http://192.168.0.5:11434", "--no-browser", "--model-dir", str(tmp_path)]) == 2
    assert "이 컴퓨터(127.0.0.1)의 Ollama만" in capsys.readouterr().err


# ---------------------------------------------------------------- 서버를 꺼도 남는 결과


@pytest.fixture
def start_kept(tmp_path, ollama):
    """같은 결과 폴더를 쓰는 서버를 켠다. 다시 부르면 껐다 켠 서버다(메모리에 있던 것은 모두 없다)."""
    from wav2txt.kept import ResultStore
    from wav2txt.summary import Summarizer

    running = []

    def stop():
        while running:
            httpd = running.pop()
            httpd.shutdown()
            httpd.server_close()

    def start(pipeline=None):
        stop()
        app = App(pipeline or FakePipeline(), {}, summarizer=Summarizer(ollama.url), results=ResultStore(tmp_path / "results"))
        app.preload()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        running.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}"

    yield start
    stop()


def get_job(base, job_id):
    status, body = request(f"{base}/api/jobs/{job_id}")
    return json.loads(body) if status == 200 else status


def test_a_result_outlives_the_server_with_its_fixes(start_kept, tmp_path):
    base = start_kept()
    job = convert(base)
    request(f"{base}/api/jobs/{job['id']}/names", data=json.dumps({"화자1": "박하늘"}).encode())
    fix(base, job["id"], 1, [{"speaker": "화자2", "text": "네, 맞아요."}])
    request(f"{base}/api/jobs/{job['id']}/terms?terms=off", data=b"")
    before = get_job(base, job["id"])
    base = start_kept()
    after = get_job(base, job["id"])
    assert after == before and after["names"] == {"화자1": "박하늘"} and after["terms"] is False
    assert after["result"]["edits"] == {"1": [{"speaker": "화자2", "text": "네, 맞아요."}]}
    # 다시 연 결과도 이어서 고칠 수 있고, 그것도 남는다
    assert fix(base, job["id"], 1, None)[0] == 200
    assert get_job(start_kept(), job["id"])["result"]["edits"] == {}


def test_the_sound_is_never_written_to_disk(start_kept, tmp_path):
    base = start_kept()
    job = convert(base)
    assert [f.name for f in (tmp_path / "results").iterdir()] == [f"{job['id']}.json"]
    assert (tmp_path / "results" / f"{job['id']}.json").stat().st_size < 5000
    assert request(f"{base}/api/jobs/{job['id']}/recording.wav")[0] == 200
    assert request(f"{start_kept()}/api/jobs/{job['id']}/recording.wav")[0] == 404


def test_the_recent_list_shows_results_from_before_the_restart(start_kept):
    base = start_kept()
    first, second = convert(base), convert(base)
    before = json.loads(request(f"{base}/api/jobs?ids={second['id']},{first['id']}")[1])
    base = start_kept()
    assert json.loads(request(f"{base}/api/jobs?ids={second['id']},nope,{first['id']}")[1]) == before
    assert json.loads(request(f"{base}/api/jobs")[1]) == {"jobs": []}  # 번호를 모르면 알려 주지 않는다


def test_results_pushed_out_of_memory_are_read_back(start_kept, monkeypatch):
    monkeypatch.setattr("wav2txt.ui.server.MAX_JOBS_KEPT", 2)
    base = start_kept()
    jobs = [convert(base) for _ in range(4)]
    assert [get_job(base, j["id"])["result"] for j in jobs] == [j["result"] for j in jobs]


def test_the_summary_is_kept_with_its_result(start_kept, ollama):
    base = start_kept()
    job = convert(base)
    assert job["summary"] is None
    started = start_summary(base, query=f"?job={job['id']}")[1]
    done = wait_summary(base, started["id"])
    kept = get_job(base, job["id"])["summary"]
    assert kept == {"model": done["model"], "text": done["text"], "unheard": done["unheard"], "source": TRANSCRIPT}
    base = start_kept()
    assert get_job(base, job["id"])["summary"] == kept
    assert json.loads(request(f"{base}/api/jobs?ids={job['id']}")[1])["jobs"][0]["summary"] is True
    # 다시 요약하다 멈추면 전에 만든 것이 그대로 있다
    ollama.gate = threading.Event()
    again = start_summary(base, query=f"?job={job['id']}")[1]["id"]
    request(f"{base}/api/summary/{again}/cancel", data=b"")
    wait_summary(base, again)
    assert get_job(base, job["id"])["summary"] == kept


def test_a_deleted_result_is_gone_for_good(start_kept, tmp_path, ollama):
    base = start_kept()
    job, other = convert(base), convert(base)
    ollama.gate = threading.Event()
    summary = start_summary(base, query=f"?job={job['id']}")[1]["id"]
    assert request(f"{base}/api/jobs/{job['id']}/delete", data=b"", headers={"Origin": "http://evil.example"})[0] == 403
    assert request(f"{base}/api/jobs/{job['id']}/delete", data=b"")[0] == 200
    assert get_job(base, job["id"]) == 404 and request(f"{base}/api/jobs/{job['id']}/recording.wav")[0] == 404
    ollama.gate.set()
    wait_summary(base, summary)  # 지운 뒤에 끝난 요약이 결과를 되살리지 않는다
    assert [f.name for f in (tmp_path / "results").iterdir()] == [f"{other['id']}.json"]
    assert request(f"{base}/api/jobs/{job['id']}/delete", data=b"")[0] == 404
    base = start_kept()  # 메모리에 없는 결과도 지운다
    assert request(f"{base}/api/jobs/{other['id']}/delete", data=b"")[0] == 200
    assert not list((tmp_path / "results").iterdir())


def test_a_running_conversion_cannot_be_deleted(start_kept):
    pipeline = FakePipeline()
    pipeline.gate = threading.Event()
    base = start_kept(pipeline)
    job = json.loads(request(base + "/api/jobs", data=wav_bytes())[1])
    assert request(f"{base}/api/jobs/{job['id']}/delete", data=b"")[0] == 400
    pipeline.gate.set()


def test_a_recording_without_speakers_outlives_the_server(start_kept):
    class NoSpeakers(FakePipeline):
        def attribute(self, *args, **kwargs):
            raise RuntimeError("화자를 나누지 못함")

    base = start_kept(NoSpeakers())
    live = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    request(f"{base}/api/live/{live}/audio?rate=16000", data=speech_bytes())
    job_id = json.loads(request(f"{base}/api/live/{live}/finish", data=b"")[1])["id"]
    for _ in range(200):
        if (job := get_job(base, job_id))["status"] == "error":
            break
        time.sleep(0.02)
    assert job["lines"]
    assert get_job(start_kept(), job_id) == job


def test_stopped_and_failed_conversions_leave_nothing(start_kept, tmp_path):
    base = start_kept()
    job = json.loads(request(base + "/api/jobs", data=b"not a wav")[1])
    for _ in range(200):
        if get_job(base, job["id"])["status"] == "error":
            break
        time.sleep(0.02)
    time.sleep(0.05)
    assert not (tmp_path / "results").exists() or not list((tmp_path / "results").iterdir())


def test_a_result_that_cannot_be_written_still_opens_and_says_why(start_kept, tmp_path):
    (tmp_path / "results").write_text("폴더 자리에 파일이 있다", encoding="utf-8")
    base = start_kept()
    job = convert(base)
    assert job["result"]["utterances"] and "저장하지 못했습니다" in job["keep_error"]
    (tmp_path / "results").unlink()
    fixed = fix(base, job["id"], 1, [{"speaker": "화자2", "text": "네, 맞아요."}])[1]
    assert fixed["keep_error"] is None and get_job(start_kept(), job["id"])["result"] == fixed["result"]


def test_a_damaged_file_is_a_missing_result(start_kept, tmp_path):
    base = start_kept()
    job = convert(base)
    path = tmp_path / "results" / f"{job['id']}.json"
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + '\n{"raw": {"utterances": 3}}\n', encoding="utf-8")
    base = start_kept()
    assert get_job(base, job["id"]) == 404


def test_the_page_is_told_how_long_results_stay(start_kept, server):
    assert json.loads(request(start_kept() + "/api/info")[1])["results_days"] == 30
    assert json.loads(request(server[0] + "/api/info")[1])["results_days"] is None


def test_main_keeps_results_beside_the_models_and_drops_old_ones(tmp_path, monkeypatch, capsys):
    import os

    from wav2txt import pipeline as pipeline_module
    from wav2txt.runtime import RuntimeInfo
    from wav2txt.ui import server as ui

    fake = FakePipeline()
    fake.runtime = RuntimeInfo("x", "x", "cpu", "float32")
    results = tmp_path / "results"
    results.mkdir()
    old = results / ("a" * 12 + ".json")
    old.write_text("{}", encoding="utf-8")
    os.utime(old, (time.time() - 31 * 86400,) * 2)
    seen = []

    def serve(self):
        for _ in range(100):
            if not old.exists():
                break
            time.sleep(0.02)
        seen.append(old.exists())
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", serve)
    monkeypatch.setattr(ui, "find_models", lambda *a: object())
    monkeypatch.setattr(ui, "block_network", lambda: None)
    monkeypatch.setattr(pipeline_module, "Wav2TxtPipeline", lambda *a, **k: fake)
    monkeypatch.delenv("WAV2TXT_RESULTS")
    assert ui.main(["--port", "0", "--no-browser", "--model-dir", str(tmp_path / "models"), "--terms", "none"]) == 0
    assert seen == [False] and str(results) in capsys.readouterr().err
    assert ui.main(["--port", "0", "--no-browser", "--model-dir", str(tmp_path / "models"), "--terms", "none", "--results", "none"]) == 0
    assert str(results) not in capsys.readouterr().err
    (tmp_path / "file").write_text("", encoding="utf-8")
    assert ui.main(["--port", "0", "--no-browser", "--model-dir", str(tmp_path), "--terms", "none", "--results", str(tmp_path / "file")]) == 2


def test_the_page_is_told_how_sure_the_model_was():
    from wav2txt.ui.server import result_to_json

    words = (Word("네", 0.0, 0.5, 0.41237), Word("맞아요", 0.5, 1.0))
    result = Result([Utterance("화자1", 0.0, 1.0, "네 맞아요", words)], list(words), [], 1.0, {})
    assert [w["confidence"] for w in result_to_json(result)["utterances"][0]["words"]] == [0.41, None]


# ---------------------------------------------------------------- 화자만 다시 나누기


class Resplitting(FakePipeline):
    """두 번째부터는 말한 사람 수에 맞춰 단어를 차례로 나눠 준다."""

    fail = None

    def attribute(self, audio, words, options, progress=lambda s: None, timings=None):
        self.attributed.append((np.asarray(audio), list(words), options, timings))
        progress("화자 분리 중")
        gate = getattr(self, "split_gate", None)
        while gate is not None and not gate.wait(0.02):
            progress("화자 분리 중 · 목소리 특징 추출 40%")
        if self.fail:
            from wav2txt.pipeline import UNKNOWN_SPEAKER

            return Result([Utterance(UNKNOWN_SPEAKER, 0.1, 1.0, "안녕하세요 네", tuple(words))], list(words), [], 1.0, {"diarize": 0.1}, [self.fail])
        n = options.num_speakers or 1
        utterances = [Utterance(f"화자{i % n + 1}", w.start, w.end, w.text, (w,)) for i, w in enumerate(words)]
        return Result(utterances, list(words), [Turn(u.start, u.end, u.speaker) for u in utterances], len(audio) / 16000, {**timings, "diarize": 0.3})


def split_again(base, job_id, query="num_speakers=1"):
    status, body = request(f"{base}/api/jobs/{job_id}/speakers?{query}", data=b"")
    return status, json.loads(body)


def test_speakers_can_be_split_again_without_transcribing_again(start_kept):
    pipeline = Resplitting()
    base = start_kept(pipeline)
    job = convert(base)
    assert job["result"]["speakers"] == ["화자1", "화자2"] and job["options"]["num_speakers"] is None
    status, started = split_again(base, job["id"])
    assert status == 202 and started["status"] in ("queued", "running") and started["result"] is None
    again = wait_job(base, job["id"])
    assert again["status"] == "done" and again["result"]["speakers"] == ["화자1"]
    assert [u["text"] for u in again["result"]["utterances"]] == ["안녕하세요", "네"]  # 받아쓴 글자는 그대로다
    assert again["options"] == {**job["options"], "num_speakers": 1}
    assert again["result"]["timings"]["transcribe"] == job["result"]["timings"]["transcribe"]
    assert len(pipeline.calls) == 1 and len(pipeline.attributed) == 1
    audio, words, options, _ = pipeline.attributed[0]
    assert audio.dtype == np.float32 and len(audio) == 16000 and [w.text for w in words] == ["안녕하세요", "네"]
    assert get_job(start_kept(), job["id"])["result"] == again["result"]  # 다시 나눈 결과가 남는다


def test_fixed_lines_are_dropped_only_when_asked(start_kept):
    base = start_kept(Resplitting())
    job = convert(base)
    fix(base, job["id"], 1, [{"speaker": "화자2", "text": "네, 맞아요."}])
    status, refused = split_again(base, job["id"])
    assert status == 409 and "고친 줄" in refused["error"]
    assert get_job(base, job["id"])["result"]["edits"] != {}
    assert split_again(base, job["id"], "num_speakers=1&edits=drop")[0] == 202
    assert wait_job(base, job["id"])["result"]["edits"] == {}


def test_names_follow_the_people_when_speakers_are_split_again(start_kept):
    class Swapped(Resplitting):
        def attribute(self, audio, words, options, **kwargs):  # 셋으로 나누며 번호가 뒤바뀐다
            result = super().attribute(audio, words, options, **kwargs)
            result.utterances[:] = [Utterance(f"화자{2 - i}", u.start, u.end, u.text, u.words) for i, u in enumerate(result.utterances)]
            return result

    base = start_kept(Swapped())
    job = convert(base)
    request(f"{base}/api/jobs/{job['id']}/names", data=json.dumps({"화자1": "박하늘", "화자9": "없는 사람"}).encode())
    split_again(base, job["id"], "num_speakers=2")
    assert wait_job(base, job["id"])["names"] == {"화자2": "박하늘"}


def test_a_failed_or_stopped_split_keeps_the_old_result(start_kept):
    pipeline = Resplitting()
    base = start_kept(pipeline)
    job = convert(base)
    pipeline.fail = "화자를 나누지 못했습니다: 메모리 부족"
    split_again(base, job["id"])
    failed = wait_job(base, job["id"])
    assert failed["status"] == "done" and "메모리 부족" in failed["error"]
    assert failed["result"] == job["result"] and failed["options"] == job["options"]
    pipeline.fail, pipeline.split_gate = None, threading.Event()
    split_again(base, job["id"])
    assert split_again(base, job["id"])[0] == 400  # 이미 나누는 중
    assert fix(base, job["id"], 1, [{"speaker": "화자1", "text": "네"}])[0] == 400
    assert request(f"{base}/api/jobs/{job['id']}/cancel", data=b"")[0] == 202
    stopped = wait_job(base, job["id"])
    assert stopped["status"] == "done" and stopped["error"] is None and stopped["result"] == job["result"]
    pipeline.split_gate = None
    split_again(base, job["id"])  # 멈춘 뒤에도 다시 할 수 있다
    assert wait_job(base, job["id"])["result"]["speakers"] == ["화자1"]


def test_splitting_again_needs_the_sound_and_a_right_number(start_kept):
    base = start_kept(Resplitting())
    job = convert(base)
    assert split_again(base, job["id"], "num_speakers=0")[0] == 400
    assert split_again(base, job["id"], "min_speakers=4&max_speakers=2")[0] == 400
    assert split_again(base, "nope")[0] == 404
    base = start_kept(Resplitting())
    status, refused = split_again(base, job["id"])
    assert status == 400 and "녹음이 서버에 남아 있지 않아" in refused["error"]


def test_lost_words_are_still_reported_after_splitting_again(start_kept):
    class Partly(Resplitting):
        def run(self, *args, **kwargs):
            result = super().run(*args, **kwargs)
            result.warnings[:] = ["받아쓰기에 실패한 조각 1개"]
            return result

    base = start_kept(Partly())
    job = convert(base)
    split_again(base, job["id"])
    result = wait_job(base, job["id"])["result"]
    assert result["speakers"] == ["화자1"] and result["warnings"] == ["받아쓰기에 실패한 조각 1개"]


# ---------------------------------------------------------------- 여러 결과를 한꺼번에


def convert_as(base, filename):
    headers = {"X-Filename": urllib.parse.quote(filename)}
    job = json.loads(request(base + "/api/jobs", data=wav_bytes(1.0), headers=headers)[1])
    return wait_job(base, job["id"])["id"]


def unzip(base, ids):
    status, body = request(f"{base}/api/jobs.zip?ids={','.join(ids)}")
    if status != 200:
        return status, json.loads(body)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert z.testzip() is None
        return status, {name: z.read(name).decode("utf-8") for name in z.namelist()}


def test_transcripts_and_summaries_come_in_one_zip(start_kept):
    base = start_kept()
    first, second = convert_as(base, "3월 3일 문의.wav"), convert_as(base, "주간 회의.m4a")
    request(f"{base}/api/jobs/{first}/names", data=json.dumps({"화자1": "박하늘"}).encode())
    fix(base, first, 1, [{"speaker": "화자2", "text": "네, 맞아요."}])
    summary = start_summary(base, query=f"?job={second}")[1]
    text = wait_summary(base, summary["id"])["text"]
    base = start_kept()  # 디스크에만 남은 것도 받는다
    status, files = unzip(base, [first, second, "0123456789ab", "nope"])
    assert status == 200 and list(files) == ["3월 3일 문의.txt", "주간 회의.txt", "주간 회의.요약.txt"]
    assert "] 박하늘: 안녕하세요" in files["3월 3일 문의.txt"] and "] 화자2: 네, 맞아요." in files["3월 3일 문의.txt"]
    assert files["주간 회의.txt"] == get_job(base, second)["result"]["txt"] and files["주간 회의.요약.txt"] == text + "\n"


def test_files_in_the_zip_never_replace_each_other_or_leave_the_folder(start_kept):
    base = start_kept()
    ids = [convert_as(base, name) for name in ("회의.wav", "회의.mp3", "회의 (2).wav", "../../몰래.wav", 'a:b?"c.wav', "가.wav", ".wav")]
    names = list(unzip(base, ids)[1])
    assert len(set(names)) == len(ids) and names[:3] == ["회의.txt", "회의 (2).txt", "회의 (2) (2).txt"]
    assert not any(set(name) & set('/\\:*?"<>|') for name in names) and "가.txt" in names
    assert all(name.removesuffix(".txt").strip(" .") for name in names)


def test_a_zip_of_nothing_says_so(start_kept):
    status, body = unzip(start_kept(), ["0123456789ab"])
    assert status == 404 and "받을 대본이 없습니다" in body["error"]


def test_a_result_can_be_summarized_without_sending_its_transcript(start_kept, ollama):
    base = start_kept()
    job = convert_as(base, "회의.wav")
    request(f"{base}/api/jobs/{job}/names", data=json.dumps({"화자1": "박하늘"}).encode())
    base = start_kept()
    made = wait_summary(base, start_summary(base, text="", query=f"?job={job}")[1]["id"])
    assert made["status"] == "done" and "] 박하늘: 안녕하세요" in made["source"]
    kept = get_job(base, job)["summary"]
    assert kept["text"] == made["text"] and kept["source"] == made["source"] == unzip(base, [job])[1]["회의.txt"]
    status, refused = start_summary(base, text="", query="?job=0123456789ab")
    assert status == 400 and "남아 있지 않습니다" in refused["error"]


def test_looking_through_old_results_does_not_push_out_the_open_one(start_kept, monkeypatch):
    from wav2txt.ui import server as module

    base = start_kept()
    old = [convert_as(base, f"{i}.wav") for i in range(4)]
    base = start_kept()
    monkeypatch.setattr(module, "MAX_JOBS_KEPT", 2)
    opened = convert_as(base, "지금.wav")
    assert unzip(base, old)[0] == 200
    for job in old:
        wait_summary(base, start_summary(base, text="", query=f"?job={job}")[1]["id"])
    assert request(f"{base}/api/jobs/{opened}/recording.wav")[0] == 200  # 보고 있는 결과의 소리가 남아 있다
    assert all(get_job(base, job)["summary"] for job in old)
