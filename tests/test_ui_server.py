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
from wav2txt.ui.server import App, make_handler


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
