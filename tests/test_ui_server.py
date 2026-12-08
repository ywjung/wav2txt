import io
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from scipy.io import wavfile

from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.ui.server import App, make_handler, speech_spans


class FakePipeline:
    def __init__(self):
        self.calls = []

    def load(self, progress=None):
        return {}

    def run(self, audio, options, progress=lambda s: None):
        self.calls.append((len(audio), options))
        progress("받아쓰는 중")
        w1, w2 = Word("안녕하세요", 0.1, 0.6), Word("네", 0.8, 1.0)
        return Result(
            utterances=[Utterance("화자1", 0.1, 0.6, "안녕하세요", (w1,)), Utterance("화자2", 0.8, 1.0, "네", (w2,))],
            words=[w1, w2],
            turns=[Turn(0.0, 0.7, "화자1"), Turn(0.7, 1.0, "화자2")],
            duration=len(audio) / 16000,
            timings={"load_asr": 9.0, "transcribe": 0.5, "diarize": 0.5},
        )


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
        if job["status"] in ("done", "error"):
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
        if job["status"] in ("done", "error"):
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


def test_speech_spans_without_word_times_use_utterance():
    assert speech_spans([Utterance("A", 1.0, 2.0, "텍스트")]) == [{"speaker": "A", "start": 1.0, "end": 2.0}]
