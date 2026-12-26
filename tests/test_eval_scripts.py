"""scripts/fetch_test_audio.py, scripts/evaluate.py의 순수 함수 시험 (네트워크·모델 없이)."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fetch = load("fetch_test_audio")
ev = load("evaluate")
SR = fetch.SR


def silent_wav(seconds):
    import io

    from scipy.io import wavfile

    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, np.zeros(int(seconds * 16000), dtype=np.int16))
    return buffer.getvalue()


def tone(seconds, freq=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ---------------------------------------------------------------- fetch_test_audio


def test_parse_and_crop_rttm():
    text = (
        "SPEAKER m 1 0.500 1.000 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER m 1 9.000 3.000 <NA> <NA> B <NA> <NA>\n"
        "SPEAKER m 1 20.000 1.000 <NA> <NA> A <NA> <NA>\n"
    )
    turns = fetch.parse_rttm(text)
    assert [(t.speaker, t.start, t.end) for t in turns] == [("A", 0.5, 1.5), ("B", 9.0, 12.0), ("A", 20.0, 21.0)]
    cropped = fetch.crop_turns(turns, 10.0)
    assert [(t.speaker, t.start, t.end) for t in cropped] == [("A", 0.5, 1.5), ("B", 9.0, 10.0)]


def test_trim_silence_keeps_voiced_part():
    audio = np.concatenate([np.zeros(SR), tone(1.0), np.zeros(SR)]).astype(np.float32)
    trimmed = fetch.trim_silence(audio)
    assert 1.0 <= len(trimmed) / SR < 1.2


def test_compose_conversation_alternates_and_matches_reference():
    utts = {s: [(tone(1.0 + i * 0.2, 200 + 50 * k), f"{s}-{i}") for i in range(4)] for k, s in enumerate("ABC")}
    mix, turns = fetch.compose_conversation(utts, minutes=0.25, overlap_prob=0.0, snr_db=None, seed=0)
    assert len(turns) >= 3
    assert all(a.speaker != b.speaker for a, b in zip(turns, turns[1:]))  # 같은 사람이 연달아 말하지 않음
    assert all(b.start >= a.end for a, b in zip(turns, turns[1:]))  # 겹침 없음
    for t in turns:  # 정답 구간 안에는 소리가, 구간 사이에는 무음이 있어야 한다
        seg = mix[int(t.start * SR) + 10 : int(t.end * SR) - 10]
        assert np.sqrt(np.mean(seg**2)) > 0.01
    gap = mix[int(turns[0].end * SR) + 10 : int(turns[1].start * SR) - 10]
    assert len(gap) == 0 or np.abs(gap).max() < 1e-6


def test_compose_conversation_overlap_and_noise():
    utts = {s: [(tone(2.0, 200 + 80 * k), s) for _ in range(6)] for k, s in enumerate("ABCD")}
    mix, turns = fetch.compose_conversation(utts, minutes=0.5, overlap_prob=1.0, snr_db=10.0, seed=1)
    assert all(b.start < a.end for a, b in zip(turns, turns[1:]))  # 모두 앞말과 겹침
    gap_free = mix[int(turns[-1].end * SR) + 100 :]
    assert np.abs(gap_free).max() > 0  # 말이 끝난 뒤에도 잡음이 있음
    assert np.abs(mix).max() <= 0.95 + 1e-6


# ---------------------------------------------------------------- evaluate


@pytest.mark.parametrize(
    "ref, hyp, expected",
    [("안녕하세요", "안녕하세요", 0.0), ("안녕 하세요.", "안녕하세요!", 0.0), ("가나다라", "가나라", 0.25), ("abcd", "", 1.0)],
)
def test_cer(ref, hyp, expected):
    assert ev.cer(ref, hyp) == pytest.approx(expected)


def test_cer_without_reference():
    assert ev.cer("", "무엇이든") is None


def test_edit_distance():
    assert ev.edit_distance("kitten", "sitting") == 3
    assert ev.edit_distance("", "abc") == 3


def test_perfect_diarization_scores_zero_and_maps_labels():
    ref = [("A", 0.0, 5.0), ("B", 5.0, 10.0)]
    hyp = [("화자1", 0.0, 5.0), ("화자2", 5.0, 10.0)]
    scores, mapping = ev.diarization_scores(ref, hyp, 10.0)
    assert scores["der"] == pytest.approx(0.0)
    assert mapping == {"화자1": "A", "화자2": "B"}


def test_missed_speech_counts_as_miss():
    scores, _ = ev.diarization_scores([("A", 0.0, 10.0)], [("화자1", 0.0, 6.0)], 10.0)
    assert scores["missed"] == pytest.approx(0.4)
    assert scores["confusion"] == pytest.approx(0.0)


def test_word_speaker_accuracy():
    ref = [("A", 0.0, 5.0), ("B", 5.0, 10.0)]
    words1 = (Word("하나", 1.0, 1.5), Word("둘", 6.0, 6.5))  # 둘째 단어는 실제로 B가 말함
    words2 = (Word("셋", 7.0, 7.5), Word("빈곳", 20.0, 20.5))  # 정답상 아무도 말하지 않는 시점은 제외
    result = Result(
        utterances=[Utterance("화자1", 1.0, 6.5, "하나 둘", words1), Utterance("화자2", 7.0, 20.5, "셋", words2)],
        words=[*words1, *words2],
        turns=[],
        duration=21.0,
    )
    acc, counted = ev.word_speaker_accuracy(result, ref, {"화자1": "A", "화자2": "B"})
    assert counted == 3
    assert acc == pytest.approx(2 / 3)


def test_edit_distance_matches_table_method():
    import random

    def table(a, b):  # 칸마다 채우는 원래 방식
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    rng = random.Random(0)
    for _ in range(500):
        alpha = rng.choice(["ab", "가나다", "abcdefg안녕"])
        a = "".join(rng.choice(alpha) for _ in range(rng.randrange(0, 70)))
        b = "".join(rng.choice(alpha) for _ in range(rng.randrange(0, 70)))
        assert ev.edit_distance(a, b) == table(a, b) == ev.edit_distance(b, a)


def test_long_korean_sets_use_every_sentence_once():
    long_sets = [s for s in fetch.KOREAN_SETS if s.all_sentences]
    assert {s.name for s in long_sets} == {"ko-long-4spk", "ko-long-10spk"}
    assert all(s.overlap_prob == 0.1 and s.snr_db is None for s in long_sets)


def test_voxconverse_sets_are_built_from_the_bundle(tmp_path, monkeypatch):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy.io import wavfile

    def wav(seconds):
        buf = io.BytesIO()
        wavfile.write(buf, 16000, np.zeros(int(seconds * 16000), dtype=np.int16))
        return buf.getvalue()

    bundle = tmp_path / "bundle.parquet"
    pq.write_table(
        pa.table({
            "audio": [{"bytes": wav(3.0), "path": "udjij.wav"}, {"bytes": wav(1.0), "path": "other.wav"}],
            "timestamps_start": [[1.5, 0.2, 2.5], [0.0]],
            "timestamps_end": [[2.0, 1.0, 9.0], [1.0]],
            "speakers": [["spk01", "spk00", "spk01"], ["spk00"]],
        }),
        bundle,
    )
    monkeypatch.setattr(fetch, "download", lambda url, dest: bundle)  # 인터넷 없이
    fetch.build_voxconverse(tmp_path, ["vox-udjij"])
    rttm = (tmp_path / "vox-udjij" / "reference.rttm").read_text().splitlines()
    assert [line.split()[3] for line in rttm] == ["0.200", "1.500", "2.500"]  # 시작 순서로 정렬
    assert rttm[-1].split()[4] == "0.500"  # 녹음 끝(3초)에서 자른다
    meta = json.loads((tmp_path / "vox-udjij" / "meta.json").read_text())
    assert meta["num_speakers"] == 2 and meta["language"] == "en" and "내부 시험용" in meta["attribution"]
    with pytest.raises(SystemExit):
        fetch.build_voxconverse(tmp_path, ["vox-nfqjx"])  # 묶음에 없는 녹음은 알린다


def test_evaluation_stops_instead_of_scoring_a_failed_diarization(tmp_path):
    from scipy.io import wavfile

    wavfile.write(tmp_path / "audio.wav", 16000, np.zeros(16000, dtype=np.int16))
    (tmp_path / "meta.json").write_text(json.dumps({"name": "s", "description": "", "kind": "", "language": "ko", "num_speakers": 1}))
    (tmp_path / "reference.rttm").write_text("SPEAKER s 1 0.000 1.000 <NA> <NA> A <NA> <NA>\n")

    class Pipeline:
        def run(self, audio, options):
            return Result([], [], [], 1.0, warnings=["화자 분리에 실패"])

    with pytest.raises(RuntimeError, match="화자 분리에 실패"):
        ev.evaluate_set(Pipeline(), tmp_path, ["auto"])
    assert not (tmp_path / "hyp-auto.txt").exists()


def test_corrected_calls_are_scored_with_and_without_the_dictionary(tmp_path):
    from wav2txt.references import save_reference
    from wav2txt.terms import Terms

    wav = silent_wav(1.0)
    corrected = {
        "duration": 1.0, "speakers": ["화자1", "화자2"], "roles": {}, "edits": {"1": []},
        "utterances": [{"speaker": "화자1", "text": "고객센터입니다"}, {"speaker": "화자2", "text": "네네"}],
        "spans": [{"speaker": "화자1", "start": 0.0, "end": 0.5}, {"speaker": "화자2", "start": 0.5, "end": 1.0}],
    }
    folder = save_reference(tmp_path, "job", "통화.wav", None, wav, corrected, {})

    class Pipeline:
        def run(self, audio, options):
            assert options.language is None
            words = (Word("고갱센터입니다", 0.0, 0.5), Word("네네", 0.5, 1.0))
            return Result([Utterance("화자1", 0.0, 1.0, "고갱센터입니다 네네", words)], list(words), [Turn(0.0, 1.0, "화자1")], 1.0)

    (row,) = ev.evaluate_set(Pipeline(), folder, ["auto"], Terms.parse("고객센터 = 고갱센터"))
    assert row["cer"] == pytest.approx(1 / 9) and row["cer_terms"] == 0
    assert row["word_speaker_accuracy"] == 0.5  # 둘째 사람의 말까지 화자1로 적었다
    # 정답의 시간이 모델이 구한 단어 시간이라 놓친 말과 없는 말은 잴 수 없다
    assert row["der"] is None and row["missed"] is None and row["false_alarm"] is None and row["confusion"] == 0.5
    report = ev.render_report([row], {}, "cpu")
    assert "0.0%" in report and "AMI" not in report and "공개 시험 녹음" not in report
    (row,) = ev.evaluate_set(Pipeline(), folder, ["auto"])
    assert row["cer_terms"] is None


def test_partial_evaluation_keeps_the_other_results(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text("{}")

    class Pipeline:
        device = "cpu"

        def __init__(self, *args, **kwargs):
            pass

        def load(self, progress):
            return {}

    def evaluate_set(pipeline, set_dir, modes, terms):
        return [{"set": set_dir.name, "mode": m, "run": run} for m in modes]

    monkeypatch.setattr(ev, "block_network", lambda: None)
    monkeypatch.setattr(ev, "find_models", lambda *a: None)
    monkeypatch.setattr(ev, "Wav2TxtPipeline", Pipeline)
    monkeypatch.setattr(ev, "evaluate_set", evaluate_set)
    monkeypatch.setattr(ev, "render_report", lambda *a: "")

    def results():
        rows = json.loads((tmp_path / "results.json").read_text())
        return {(r["set"], r["mode"]): r["run"] for r in rows}

    run = 1
    ev.main(["--sets", str(tmp_path)])
    run = 2
    ev.main(["--sets", str(tmp_path), "--only", "b", "--modes", "auto"])
    assert results() == {("a", "auto"): 1, ("a", "known"): 1, ("b", "auto"): 2, ("b", "known"): 1}
    run = 3
    ev.main(["--sets", str(tmp_path), "--modes", "known"])
    assert results() == {("a", "auto"): 1, ("a", "known"): 3, ("b", "auto"): 2, ("b", "known"): 3}


def test_download_cut_short_is_not_kept(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        sent = 300

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * self.sent)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url, dest = f"http://127.0.0.1:{server.server_port}/a.wav", tmp_path / "a.wav"
    try:
        with pytest.raises(OSError, match="끊"):
            fetch.download(url, dest)
        assert list(tmp_path.iterdir()) == []  # 전에는 잘린 파일이 남아, 다시 실행해도 받지 않았다
        Handler.sent = 1000
        assert fetch.download(url, dest).stat().st_size == 1000
    finally:
        server.shutdown()
        server.server_close()
