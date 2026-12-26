"""wav2txt 명령으로 여러 파일·폴더를 한 번에 변환한다 (모델 없이 가짜 파이프라인으로)."""

import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wav2txt import cli
from wav2txt.cli import InputError, plan_jobs


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF")
    return path


def test_folder_expands_to_audio_files(tmp_path):
    for name in ["b.wav", "a.m4a", "notes.txt", ".hidden.wav", "c.WAV"]:
        touch(tmp_path / "in" / name)
    jobs = plan_jobs([tmp_path / "in"], None, can_convert=True)
    assert [s.name for s, _ in jobs] == ["a.m4a", "b.wav", "c.WAV"]
    assert all(d == s.with_suffix(".txt") for s, d in jobs)
    wav_only = plan_jobs([tmp_path / "in"], None, can_convert=False)  # 변환 도구가 없으면 WAV만
    assert [s.name for s, _ in wav_only] == ["b.wav", "c.WAV"]


def test_output_is_a_file_for_one_input_and_a_folder_for_many(tmp_path):
    a, b = touch(tmp_path / "a.wav"), touch(tmp_path / "b.wav")
    assert plan_jobs([a], tmp_path / "out.txt", True) == [(a, tmp_path / "out.txt")]
    jobs = plan_jobs([a, b, a], tmp_path / "out", True)  # 같은 파일은 한 번만
    assert jobs == [(a, tmp_path / "out" / "a.txt"), (b, tmp_path / "out" / "b.txt")]
    (tmp_path / "dir").mkdir()
    assert plan_jobs([a], tmp_path / "dir", True) == [(a, tmp_path / "dir" / "a.txt")]


def test_problems_are_reported_before_converting(tmp_path):
    a = touch(tmp_path / "x" / "회의.wav")
    b = touch(tmp_path / "y" / "회의.wav")
    with pytest.raises(InputError, match="이름이 겹칩니다"):
        plan_jobs([a, b], tmp_path / "out", True)
    with pytest.raises(InputError, match="입력 파일이 없습니다"):
        plan_jobs([a, tmp_path / "missing.wav"], None, True)
    (tmp_path / "empty").mkdir()
    with pytest.raises(InputError, match="변환할 오디오 파일이 없습니다"):
        plan_jobs([tmp_path / "empty"], None, True)
    with pytest.raises(InputError, match="폴더여야"):
        plan_jobs([a, b], touch(tmp_path / "file.txt"), True)
    with pytest.raises(InputError, match="덮어씁니다"):
        plan_jobs([touch(tmp_path / "t.txt")], None, True)


class FakePipeline:
    """모델 없이: 'bad'가 들어간 파일은 실패시키고, 나머지는 한 줄짜리 결과를 낸다. 모델은 한 번만 만든다."""

    created = 0

    def __init__(self, paths, device="auto", terms=None):
        FakePipeline.created += 1
        FakePipeline.terms = terms
        self.runtime = SimpleNamespace(summary=lambda: "CPU (fp32)")

    def run(self, audio, options, progress=None):
        return SimpleNamespace(txt=f"[00:00:00 - 00:00:01] 화자1: {len(audio)}\n", words=[1], speakers=["화자1"], utterances=[1], timings={}, turns=[1], roles={}, warnings=[])


def fake_load_audio(path):
    if "bad" in Path(path).name:
        raise ValueError("읽을 수 없는 오디오 파일입니다")
    return np.zeros(16000, dtype=np.float32)


@pytest.fixture
def fake_models(monkeypatch):
    import wav2txt.audio
    import wav2txt.pipeline

    FakePipeline.created = 0
    monkeypatch.setattr(cli, "block_network", lambda: None)  # 진짜로 막으면 같은 프로세스의 뒤 테스트가 막힌다
    monkeypatch.setattr(cli, "find_models", lambda *a: object())
    monkeypatch.setattr(wav2txt.pipeline, "Wav2TxtPipeline", FakePipeline)
    monkeypatch.setattr(wav2txt.audio, "load_audio", fake_load_audio)


def test_batch_converts_every_file_with_one_model_load(tmp_path, fake_models, capsys):
    folder = tmp_path / "meetings"
    a, b = touch(folder / "a.wav"), touch(folder / "b.wav")
    assert cli.main([str(folder), "-o", str(tmp_path / "out")]) == 0
    assert FakePipeline.created == 1
    assert (tmp_path / "out" / "a.txt").read_text(encoding="utf-8").endswith("화자1: 16000\n")
    assert (tmp_path / "out" / "b.txt").is_file()
    err = capsys.readouterr().err
    assert "[1/2] a.wav" in err and "[2/2] b.wav" in err and "완료: 성공 2개 · 실패 0개" in err


def test_failed_file_does_not_stop_the_rest(tmp_path, fake_models, capsys):
    good1, bad, good2 = touch(tmp_path / "1.wav"), touch(tmp_path / "2-bad.wav"), touch(tmp_path / "3.wav")
    assert cli.main([str(good1), str(bad), str(good2)]) == 1
    assert good1.with_suffix(".txt").is_file() and good2.with_suffix(".txt").is_file()
    assert not bad.with_suffix(".txt").exists()
    err = capsys.readouterr().err
    assert "성공 2개 · 실패 1개" in err and "2-bad.wav - 읽을 수 없는 오디오" in err


def test_single_file_keeps_the_old_output_and_log(tmp_path, fake_models, capsys):
    wav = touch(tmp_path / "회의.wav")
    assert cli.main([str(wav)]) == 0
    assert wav.with_suffix(".txt").is_file()
    err = capsys.readouterr().err
    assert "[1/1]" not in err and "완료:" not in err and "저장:" in err


def test_input_problem_stops_before_loading_models(tmp_path, fake_models, capsys):
    assert cli.main([str(tmp_path / "없음.wav")]) == 2
    assert FakePipeline.created == 0


def test_speaker_names_and_terms(tmp_path, fake_models, monkeypatch):
    from wav2txt.models import Utterance

    utts = [Utterance("화자1", 0.0, 1.0, "안녕하십니까"), Utterance("화자2", 1.0, 2.0, "네")]
    monkeypatch.setattr(
        FakePipeline, "run",
        lambda self, audio, options, progress=None: SimpleNamespace(
            txt="원래\n", words=[1], speakers=["화자1", "화자2"], utterances=utts, timings={}, turns=[1], roles={}, warnings=[]
        ),
    )
    terms = tmp_path / "terms.txt"
    terms.write_text("S2B = 에스투비\n", encoding="utf-8")
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", "상담원, 고객", "--terms", str(terms)]) == 0
    assert src.with_suffix(".txt").read_text(encoding="utf-8").splitlines() == [
        "[00:00:00 - 00:00:01] 상담원: 안녕하십니까",
        "[00:00:01 - 00:00:02] 고객: 네",
    ]
    assert len(FakePipeline.terms) == 1


def call_result(self, audio, options, progress=None):
    from wav2txt.models import Utterance

    utts = [Utterance("화자1", 0.0, 1.0, "여보세요?"), Utterance("화자2", 1.0, 2.0, "네, 무엇을 도와드릴까요?", overlap=("화자1",))]
    return SimpleNamespace(
        txt="[00:00:00 - 00:00:01] 화자1: 여보세요?\n", words=[1], speakers=["화자1", "화자2"], utterances=utts,
        timings={}, turns=[1], roles={"화자1": "고객", "화자2": "상담원"}, warnings=[],
    )


def test_call_center_recordings_are_saved_with_roles(tmp_path, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(FakePipeline, "run", call_result)
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src)]) == 0
    assert src.with_suffix(".txt").read_text(encoding="utf-8").splitlines() == [
        "[00:00:00 - 00:00:01] 고객: 여보세요?",
        "[00:00:01 - 00:00:02] 상담원: 네, 무엇을 도와드릴까요? (동시 발화: 고객)",
    ]
    assert "고객센터 통화로 보여 이름을 바꿔 적습니다: 화자1 → 고객, 화자2 → 상담원" in capsys.readouterr().err


@pytest.mark.parametrize(("names", "expected"), [("민원인,담당자", ["민원인", "담당자"]), ("화자1,화자2", ["화자1", "화자2"]), (",담당자", ["화자1", "담당자"])])
def test_given_names_win_over_roles(tmp_path, fake_models, monkeypatch, capsys, names, expected):
    monkeypatch.setattr(FakePipeline, "run", call_result)
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", names]) == 0
    lines = src.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    assert [line.split("] ")[1].split(":")[0] for line in lines] == expected
    assert "고객센터 통화" not in capsys.readouterr().err


def test_bad_terms_or_names_stop_before_loading(tmp_path, fake_models, capsys):
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--terms", str(tmp_path / "none.txt")]) == 2
    assert cli.main([str(src), "--speaker-names", " , "]) == 2
    assert FakePipeline.created == 0
    err = capsys.readouterr().err
    assert "용어 사전 파일이 없습니다" in err and "--speaker-names" in err


def test_unwritable_output_and_unknown_language_stop_before_loading(tmp_path, fake_models, capsys):
    src = touch(tmp_path / "call.wav")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        assert cli.main([str(src), "-o", str(locked / "a.txt")]) == 2
        assert cli.main([str(src), "-o", str(locked / "sub" / "a.txt")]) == 2
    finally:
        locked.chmod(0o755)
    assert cli.main([str(src), "--language", "xx"]) == 2
    assert FakePipeline.created == 0
    err = capsys.readouterr().err
    assert "쓸 수 없습니다" in err and "만들 수 없습니다" in err and "지원하지 않는 언어" in err


def test_blank_name_keeps_its_place(tmp_path, fake_models, monkeypatch):
    from wav2txt.models import Utterance

    utts = [Utterance("화자1", 0.0, 1.0, "안녕하십니까"), Utterance("화자2", 1.0, 2.0, "네")]
    monkeypatch.setattr(
        FakePipeline, "run",
        lambda self, audio, options, progress=None: SimpleNamespace(
            txt="", words=[1], speakers=["화자1", "화자2"], utterances=utts, timings={}, turns=[1], roles={}, warnings=[]
        ),
    )
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", ",고객"]) == 0
    assert [l.split("] ")[1] for l in src.with_suffix(".txt").read_text(encoding="utf-8").splitlines()] == [
        "화자1: 안녕하십니까", "고객: 네",
    ]


def test_no_speech_is_warned(tmp_path, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(
        FakePipeline, "run",
        lambda self, audio, options, progress=None: SimpleNamespace(txt="", words=[], speakers=[], utterances=[], timings={}, turns=[], roles={}, warnings=[]),
    )
    assert cli.main([str(touch(tmp_path / "silent.wav"))]) == 0
    err = capsys.readouterr().err
    assert "말소리를 찾지 못해" in err and "시간: 합계 0.0초" in err


def test_missing_speakers_are_saved_but_reported(tmp_path, fake_models, monkeypatch, capsys):
    def run(self, audio, options, progress=None):
        return SimpleNamespace(
            txt="[00:00:00 - 00:00:01] 화자 미확인: 네\n", words=[1], speakers=["화자 미확인"], utterances=[1],
            timings={}, turns=[], roles={}, warnings=["화자 분리에 실패해 화자 구분 없이 저장합니다"],
        )

    a, b = touch(tmp_path / "a.wav"), touch(tmp_path / "b.wav")
    monkeypatch.setattr(FakePipeline, "run", run)
    assert cli.main([str(a), str(b)]) == 1  # 스크립트에서 부른 쪽이 온전한 대본이 아님을 알 수 있게
    assert "화자 미확인: 네" in a.with_suffix(".txt").read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "[1/2] 주의: 화자 분리에 실패해" in err and "화자 1명" not in err
    assert "성공 0개 · 화자 구분 없이 저장 2개 · 실패 0개" in err and "화자 구분 없음: " + str(a) in err


def test_missing_speakers_do_not_overwrite_an_earlier_transcript(tmp_path, fake_models, monkeypatch, capsys):
    def run(self, audio, options, progress=None):
        return SimpleNamespace(
            txt="[00:00:00 - 00:00:01] 화자 미확인: 네\n", words=[1], speakers=["화자 미확인"], utterances=[1],
            timings={}, turns=[], roles={}, warnings=["화자 분리에 실패해 화자 구분 없이 저장합니다"],
        )

    wav, earlier = touch(tmp_path / "a.wav"), tmp_path / "a.txt"
    earlier.write_text("[00:00:00 - 00:00:01] 상담원: 네\n", encoding="utf-8")
    monkeypatch.setattr(FakePipeline, "run", run)
    assert cli.main([str(wav)]) == 1
    assert "상담원" in earlier.read_text(encoding="utf-8")
    saved = tmp_path / "a (화자 구분 없음).txt"
    assert "화자 미확인" in saved.read_text(encoding="utf-8")
    assert f"저장: {saved}" in capsys.readouterr().err


@pytest.mark.parametrize("a, b", [("A.wav", "a.wav"), ("가나.wav", unicodedata.normalize("NFD", "가나.wav"))])
def test_outputs_that_are_one_file_on_a_mac_disk_are_refused(a, b, tmp_path, monkeypatch):
    # 맥 디스크는 대소문자도, 한글을 풀어 쓴 이름(NFD)도 구분하지 않아 뒤의 대본이 앞의 대본을 말없이 덮어썼다
    first, second = touch(tmp_path / "x" / a), touch(tmp_path / "y" / b)
    monkeypatch.setattr("sys.platform", "darwin")
    with pytest.raises(InputError, match="겹칩니다"):
        plan_jobs([first, second], tmp_path / "out", True)
    monkeypatch.setattr("sys.platform", "linux")  # 리눅스에서는 서로 다른 파일이다
    assert len(plan_jobs([first, second], tmp_path / "out", True)) == 2


def test_one_file_under_two_spellings_is_converted_once(tmp_path):
    # 맥에서는 폴더에서 찾은 이름(NFD)과 입력한 이름(NFC)이 달라도 한 파일이다. 전체를 거절하지 않고 한 번만 변환한다
    song = touch(tmp_path / "Call.wav")
    other = tmp_path / "call.wav"
    if not other.exists():
        pytest.skip("대소문자를 구분하는 디스크")
    nfd = touch(tmp_path / unicodedata.normalize("NFD", "통화.wav"))
    jobs = plan_jobs([song, other, nfd, tmp_path / "통화.wav"], None, True)
    assert len(jobs) == 2


def test_output_ending_with_a_slash_is_a_folder(tmp_path, monkeypatch):
    # 'out/'을 파일로 보아 out이라는 이름의 TXT가 생기고, 다음에 여러 파일을 변환할 때 그 때문에 거절됐다
    src, out = touch(tmp_path / "a.wav"), tmp_path / "out"
    seen = []
    monkeypatch.setattr(cli, "block_network", lambda: None)
    monkeypatch.setattr(cli, "check_writable", lambda jobs: seen.append(jobs) or (_ for _ in ()).throw(InputError("여기까지")))
    assert cli.main([str(src), "-o", f"{out}/"]) == 2
    assert seen == [[(src, out / "a.txt")]]
    cli.main([str(src), "-o", str(out)])
    assert seen[1] == [(src, out)]


def test_unreadable_input_folder_is_a_clear_error(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "녹음"
    folder.mkdir()
    monkeypatch.setattr(cli, "block_network", lambda: None)
    monkeypatch.setattr(Path, "iterdir", lambda self: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    assert cli.main([str(folder)]) == 2
    assert "폴더를 읽을 수 없습니다" in capsys.readouterr().err
