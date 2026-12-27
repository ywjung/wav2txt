"""끝난 결과를 디스크에 남기고 다시 여는 저장소. 대화는 모두 지어낸 것이다."""

import json
import os
import stat
import time

import pytest

from wav2txt.kept import ResultStore, resolve_results_dir, result_from_record, result_to_record
from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result

ID = "0123456789ab"


def result():
    words = [Word("의자", 0.1, 0.4, confidence=0.5), Word("왔어요.", 0.4, 0.9)]
    return Result([Utterance("화자1", 0.1, 0.9, "의자 왔어요.", tuple(words), ("화자2",))], words, [Turn(0.0, 1.0, "화자1")], 1.0, {"transcribe": 0.5}, ["주의"])


def test_a_result_comes_back_as_it_was():
    back = result_from_record(json.loads(json.dumps(result_to_record(result()))))
    assert back == result()
    assert back.utterances[0].words == result().utterances[0].words  # 발화의 단어와 확신은 == 가 견주지 않는다
    assert [w.confidence for w in back.words] == [0.5, None] == [w.confidence for w in back.utterances[0].words]


def test_saves_lists_loads_and_deletes(tmp_path):
    store = ResultStore(tmp_path / "results")
    store.save(ID, {"filename": "통화.wav"}, {"names": {"화자1": "박하늘"}})
    assert store.item(ID) == {"filename": "통화.wav"}
    assert store.load(ID) == {"names": {"화자1": "박하늘"}}
    store.delete(ID)
    assert store.item(ID) is None and store.load(ID) is None
    store.delete(ID)  # 이미 없어도 된다


def test_only_this_user_can_read_the_results(tmp_path):
    store = ResultStore(tmp_path / "results")
    store.save(ID, {}, {})
    assert stat.S_IMODE((tmp_path / "results").stat().st_mode) == 0o700
    assert [stat.S_IMODE(f.stat().st_mode) for f in (tmp_path / "results").iterdir()] == [0o600]


@pytest.mark.parametrize("name", ["../secret", "/etc/passwd", "", "0123456789AB", "0123456789ab.json", "x" * 12])
def test_only_job_numbers_become_file_names(tmp_path, name):
    (tmp_path / "secret.json").write_text("{}\n{}\n", encoding="utf-8")
    store = ResultStore(tmp_path / "results")
    assert store.item(name) is None and store.load(name) is None
    store.delete(name)
    assert (tmp_path / "secret.json").exists()
    with pytest.raises(ValueError):
        store.save(name, {}, {})


@pytest.mark.parametrize("text", ["", "{}", "글자", '{"version": 999, "item": {}}\n{}\n', '{"version": 1, "item": {}}\n{"names": {'])
def test_a_broken_file_is_a_missing_result(tmp_path, text):
    (tmp_path / f"{ID}.json").write_text(text, encoding="utf-8")
    assert ResultStore(tmp_path).load(ID) is None


def test_old_results_are_dropped_and_other_files_stay(tmp_path):
    store = ResultStore(tmp_path, days=30)
    old, new, foreign = "a" * 12, "b" * 12, tmp_path / "메모.json"
    store.save(old, {}, {})
    store.save(new, {}, {})
    foreign.write_text("내 파일", encoding="utf-8")
    (tmp_path / f"{old}.json.tmp").write_text("쓰다 만 것", encoding="utf-8")
    past = time.time() - 31 * 86400
    for f in (tmp_path / f"{old}.json", tmp_path / f"{old}.json.tmp", foreign):
        os.utime(f, (past, past))
    os.utime(tmp_path / f"{new}.json", (time.time() - 29 * 86400,) * 2)
    store.drop_old()
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted([f"{new}.json", "메모.json"])


def test_the_folder_sits_beside_the_models_unless_told(tmp_path, monkeypatch):
    monkeypatch.delenv("WAV2TXT_RESULTS", raising=False)
    assert resolve_results_dir(None, tmp_path / "models") == (tmp_path / "results", False)
    assert resolve_results_dir("none", tmp_path / "models") == (None, True)
    assert resolve_results_dir(str(tmp_path / "x"), tmp_path / "models") == (tmp_path / "x", True)
    monkeypatch.setenv("WAV2TXT_RESULTS", "none")
    assert resolve_results_dir(None, tmp_path / "models") == (None, True)
