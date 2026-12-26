"""화면에서 고친 대본을 정답 원고로 저장하기. 대화는 지어낸 것이다."""

import json

import pytest

from wav2txt.references import ReferenceExists, save_reference


def result(**changes):
    return {
        "duration": 6.0, "speakers": ["화자1", "화자2", "화자3"], "roles": {"화자1": "상담원", "화자2": "고객"},
        "utterances": [
            {"speaker": "화자1", "text": "무엇을 도와드릴까요?"},
            {"speaker": "화자2", "text": "의자요. 색: 파랑"},
            {"speaker": "화자1", "text": ""},
            {"speaker": "화자3", "text": "네."},
        ],
        "spans": [
            {"speaker": "화자1", "start": 0.0, "end": 2.0}, {"speaker": "화자2", "start": 2.5, "end": 4.0},
            {"speaker": "화자3", "start": 5.0, "end": 5.0}, {"speaker": "화자3", "start": 5.0, "end": 5.5},
        ],
        "edits": {"1": [], "2": []}, **changes,
    }


def save(folder, job="job1", filename="3월 통화.mp3", wav=b"RIFF-1", names=None, **kwargs):
    return save_reference(folder, job, filename, "ko", wav, result(), names or {}, **kwargs)


def test_a_corrected_transcript_becomes_an_evaluation_set(tmp_path):
    folder = save(tmp_path / "calls")
    assert folder == tmp_path / "calls" / "3월_통화"  # RTTM은 빈칸으로 칸을 나눈다
    assert (folder / "audio.wav").read_bytes() == b"RIFF-1"
    assert (folder / "reference.txt").read_text(encoding="utf-8").splitlines() == ["화자1: 무엇을 도와드릴까요?", "화자2: 의자요. 색: 파랑", "화자3: 네."]
    rows = [line.split() for line in (folder / "reference.rttm").read_text(encoding="utf-8").splitlines()]
    assert [(r[7], r[3], r[4]) for r in rows] == [("화자1", "0.000", "2.000"), ("화자2", "2.500", "1.500"), ("화자3", "5.000", "0.500")]
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert {k: meta[k] for k in ("name", "kind", "language", "num_speakers", "duration", "fixed_lines")} == {
        "name": "3월_통화", "kind": "corrected", "language": "ko", "num_speakers": 3, "duration": 6.0, "fixed_lines": 2}


def test_speakers_given_the_same_name_are_one_person(tmp_path):
    folder = save(tmp_path, names={"화자3": "고객"})
    assert [line.split(": ")[0] for line in (folder / "reference.txt").read_text(encoding="utf-8").splitlines()] == ["화자1", "화자2", "화자2"]
    assert json.loads((folder / "meta.json").read_text(encoding="utf-8"))["num_speakers"] == 2


def test_careful_corrections_are_not_overwritten_by_a_new_conversion(tmp_path):
    first = save(tmp_path)
    assert save(tmp_path) == first  # 같은 결과를 더 고쳐 다시 저장
    with pytest.raises(ReferenceExists):
        save(tmp_path, job="job2")
    assert save(tmp_path, job="job2", replace=True) == first
    assert save(tmp_path, job="job3", wav=b"RIFF-2") == tmp_path / "3월_통화-2"  # 이름만 같은 다른 녹음


@pytest.mark.parametrize("filename, folder", [("../../밖.wav", "밖"), ("a/b:c.wav", "b_c"), ("..", "녹음"), ("", "녹음"), ("가" * 200 + ".wav", "가" * 60)])
def test_the_folder_name_stays_inside(tmp_path, filename, folder):
    assert save(tmp_path, filename=filename) == tmp_path / folder
