import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote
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

    # 녹음 WAV는 서버가 한 번 준다 (16kHz mono 16bit)
    status, body = request(f"{base}/api/jobs/{job['id']}/recording.wav")
    assert status == 200
    rate, data = wavfile.read(io.BytesIO(body))
    assert rate == 16000 and data.dtype == np.int16 and len(data) == 40000
    assert request(f"{base}/api/jobs/{job['id']}/recording.wav")[0] == 404

    # 끝난 녹음에는 더 보낼 수 없다
    assert request(f"{base}/api/live/{live_id}/audio", data=speech_bytes())[0] == 404
    assert request(f"{base}/api/live/{live_id}/finish", data=b"")[0] == 404


def test_live_resamples_other_rates(server):
    base, pipeline = server
    live_id = json.loads(request(base + "/api/live", data=b"")[1])["id"]
    reply = json.loads(request(f"{base}/api/live/{live_id}/audio?rate=48000", data=speech_bytes(48000))[1])
    assert reply["duration"] == 2.5 and len(reply["lines"]) == 1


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
    assert job["status"] == "done" and len(job["result"]["warnings"]) == 1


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


def test_recording_wav_only_for_finished_live_jobs(server):
    base, _ = server
    job = json.loads(request(base + "/api/jobs", data=wav_bytes(1.0))[1])
    wait_job(base, job["id"])
    assert request(f"{base}/api/jobs/{job['id']}/recording.wav")[0] == 404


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


def test_terms_apply_to_live_lines(terms_server):
    base, path = terms_server()
    path.write_text("반갑습니다 = 안녕하세요\n", encoding="utf-8")  # 서버를 다시 켜지 않아도 바뀐 파일을 쓴다
    live = json.loads(request(base + "/api/live?language=ko", data=b"")[1])
    status, body = request(f"{base}/api/live/{live['id']}/audio?rate=16000", data=speech_bytes())
    assert status == 200 and [line["text"] for line in json.loads(body)["lines"]] == ["반갑습니다."]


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
