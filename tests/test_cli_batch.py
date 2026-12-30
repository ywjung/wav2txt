"""wav2txt 명령으로 여러 파일·폴더를 한 번에 변환한다 (모델 없이 가짜 파이프라인으로)."""

import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wav2txt import cli
from wav2txt.cli import REPORT_NAME, InputError, plan_jobs
from wav2txt.models import Turn, Utterance, Word
from wav2txt.pipeline import Result
from wav2txt.report import Report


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


def result(*rows, warnings=(), sure=0.9, **timings):
    """1초에 한 줄씩 말한 결과. 줄은 (화자, 말)이나 (화자, 말, 겹쳐 말한 화자)."""
    lines = [
        Utterance(who, float(i), i + 1.0, text, (Word(text, float(i), i + 1.0, sure),), tuple(overlap))
        for i, (who, text, *overlap) in enumerate(rows)
    ]
    turns = [] if warnings else [Turn(u.start, u.end, u.speaker) for u in lines]
    return Result(lines, [w for u in lines for w in u.words], turns, 1.0, timings, list(warnings))


def returns(*rows, **more):
    return lambda self, audio, options, progress=None: result(*rows, **more)


class FakePipeline:
    """모델 없이: 'bad'가 들어간 파일은 실패시키고, 나머지는 한 줄짜리 결과를 낸다. 모델은 한 번만 만든다."""

    created = 0

    def __init__(self, paths, device="auto", terms=None):
        FakePipeline.created += 1
        FakePipeline.terms = terms
        self.runtime = SimpleNamespace(summary=lambda: "CPU (fp32)")

    def run(self, audio, options, progress=None):
        return result(("화자1", str(len(audio))))

    def transcribe_clips(self, clips, options):
        return [[] for _ in clips]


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
    monkeypatch.setattr(FakePipeline, "run", returns(("화자1", "안녕하십니까"), ("화자2", "네")))
    terms = tmp_path / "terms.txt"
    terms.write_text("S2B = 에스투비\n", encoding="utf-8")
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", "상담원, 고객", "--terms", str(terms)]) == 0
    assert src.with_suffix(".txt").read_text(encoding="utf-8").splitlines() == [
        "[00:00:00 - 00:00:01] 상담원: 안녕하십니까",
        "[00:00:01 - 00:00:02] 고객: 네",
    ]
    assert len(FakePipeline.terms) == 1


call_result = returns(
    ("화자1", "여보세요?"), ("화자2", "네, 무엇을 도와드릴까요?", "화자1"),
    ("화자1", "의자 색이 달라요."), ("화자2", "확인해 드리겠습니다."),
)


def test_call_center_recordings_are_saved_with_roles(tmp_path, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(FakePipeline, "run", call_result)
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src)]) == 0
    assert src.with_suffix(".txt").read_text(encoding="utf-8").splitlines() == [
        "[00:00:00 - 00:00:01] 고객: 여보세요?",
        "[00:00:01 - 00:00:02] 상담원: 네, 무엇을 도와드릴까요? (동시 발화: 고객)",
        "[00:00:02 - 00:00:03] 고객: 의자 색이 달라요.",
        "[00:00:03 - 00:00:04] 상담원: 확인해 드리겠습니다.",
    ]
    assert "고객센터 통화로 보여 이름을 바꿔 적습니다: 화자1 → 고객, 화자2 → 상담원" in capsys.readouterr().err


@pytest.mark.parametrize(("names", "expected"), [("민원인,담당자", ["민원인", "담당자"]), ("화자1,화자2", ["화자1", "화자2"]), (",담당자", ["화자1", "담당자"])])
def test_given_names_win_over_roles(tmp_path, fake_models, monkeypatch, capsys, names, expected):
    monkeypatch.setattr(FakePipeline, "run", call_result)
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", names]) == 0
    lines = src.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    assert [line.split("] ")[1].split(":")[0] for line in lines] == expected * 2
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
    monkeypatch.setattr(FakePipeline, "run", returns(("화자1", "안녕하십니까"), ("화자2", "네")))
    src = touch(tmp_path / "call.wav")
    assert cli.main([str(src), "--speaker-names", ",고객"]) == 0
    assert [l.split("] ")[1] for l in src.with_suffix(".txt").read_text(encoding="utf-8").splitlines()] == [
        "화자1: 안녕하십니까", "고객: 네",
    ]


def test_no_speech_is_warned(tmp_path, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(FakePipeline, "run", returns())
    assert cli.main([str(touch(tmp_path / "silent.wav"))]) == 0
    err = capsys.readouterr().err
    assert "말소리를 찾지 못해" in err and "시간: 합계 0.0초" in err


without_speakers = returns(("화자 미확인", "네"), warnings=["화자 분리에 실패해 화자 구분 없이 저장합니다"])


def test_missing_speakers_are_saved_but_reported(tmp_path, fake_models, monkeypatch, capsys):
    a, b = touch(tmp_path / "a.wav"), touch(tmp_path / "b.wav")
    monkeypatch.setattr(FakePipeline, "run", without_speakers)
    assert cli.main([str(a), str(b)]) == 1  # 스크립트에서 부른 쪽이 온전한 대본이 아님을 알 수 있게
    assert "화자 미확인: 네" in a.with_suffix(".txt").read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "[1/2] 주의: 화자 분리에 실패해" in err and "화자 1명" not in err
    assert "성공 0개 · 화자 구분 없이 저장 2개 · 실패 0개" in err and "화자 구분 없음: " + str(a) in err


def test_missing_speakers_do_not_overwrite_an_earlier_transcript(tmp_path, fake_models, monkeypatch, capsys):
    wav, earlier = touch(tmp_path / "a.wav"), tmp_path / "a.txt"
    earlier.write_text("[00:00:00 - 00:00:01] 상담원: 네\n", encoding="utf-8")
    monkeypatch.setattr(FakePipeline, "run", without_speakers)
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


def test_a_folder_also_gets_a_report(tmp_path, fake_models, capsys):
    folder, out = tmp_path / "in", tmp_path / "out"
    touch(folder / "a.wav"), touch(folder / "b.wav")
    assert cli.main([str(folder), "-o", str(out)]) == 0
    page = (out / REPORT_NAME).read_text(encoding="utf-8")
    assert "녹음 2개" in page and 'href="a.txt"' in page and 'href="../in/b.wav"' in page and "CPU (fp32)" in page
    assert f"보고서 저장: {out / REPORT_NAME}" in capsys.readouterr().err


def test_a_report_is_made_when_asked_and_left_out_when_not_wanted(tmp_path, fake_models):
    one, more = touch(tmp_path / "one" / "a.wav"), touch(tmp_path / "more" / "b.wav").parent
    assert cli.main([str(one)]) == 0
    assert not (tmp_path / "one" / REPORT_NAME).exists()  # 한 개를 변환할 때는 대본만
    assert cli.main([str(one), "--report"]) == 0
    assert (tmp_path / "one" / REPORT_NAME).is_file()
    assert cli.main([str(more), "--no-report"]) == 0
    assert (more / "b.txt").is_file() and not (more / REPORT_NAME).exists()


def test_the_report_of_scattered_recordings_is_beside_the_first(tmp_path, fake_models):
    a, b = touch(tmp_path / "x" / "a.wav"), touch(tmp_path / "y" / "b.wav")
    assert cli.main([str(a), str(b)]) == 0
    assert 'href="../y/b.txt"' in (tmp_path / "x" / REPORT_NAME).read_text(encoding="utf-8")


def test_the_report_tells_of_failures_and_the_file_really_saved(tmp_path, fake_models, monkeypatch):
    touch(tmp_path / "a.wav"), touch(tmp_path / "bad.wav")
    (tmp_path / "a.txt").write_text("앞서 만든 대본", encoding="utf-8")
    monkeypatch.setattr(FakePipeline, "run", without_speakers)
    assert cli.main([str(tmp_path)]) == 1
    page = (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    assert "읽을 수 없는 오디오" in page and "화자 분리에 실패해" in page
    assert "a%20%28%ED%99%94" in page and 'href="a.txt"' not in page  # 'a (화자 구분 없음).txt'


def test_a_place_that_cannot_hold_the_report_stops_before_converting(tmp_path, fake_models, capsys):
    folder = touch(tmp_path / "in" / "a.wav").parent
    (folder / REPORT_NAME).mkdir()
    assert cli.main([str(folder)]) == 2
    single = touch(tmp_path / "b.wav")
    assert cli.main([str(single), "-o", str(tmp_path / REPORT_NAME), "--report"]) == 2  # 대본과 보고서가 한 파일
    assert cli.main([str(touch(tmp_path / "c.txt")), "--summary", "--report"]) == 2
    assert FakePipeline.created == 0
    err = capsys.readouterr().err
    assert "쓸 수 없습니다" in err and "겹칩니다" in err and "보고서는 녹음을 변환할 때만" in err


def test_a_report_that_cannot_be_saved_keeps_the_transcripts(tmp_path, fake_models, monkeypatch, capsys):
    folder = touch(tmp_path / "in" / "a.wav").parent
    monkeypatch.setattr(Report, "write", lambda self: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    assert cli.main([str(folder)]) == 1
    assert (folder / "a.txt").is_file() and "보고서를 저장하지 못했습니다" in capsys.readouterr().err


def test_places_to_check_are_counted_in_the_log(tmp_path, fake_models, monkeypatch, capsys):
    rows = [("화자1", "삼백이십"), ("화자2", "네")]
    monkeypatch.setattr(FakePipeline, "run", returns(*rows, sure=0.3))
    src = touch(tmp_path / "a.wav")
    assert cli.main([str(src)]) == 0
    assert "확인할 곳 1곳: 자신 없는 숫자 1 (자리는 --report로 만드는 보고서에 나옵니다)" in capsys.readouterr().err
    assert cli.main([str(src), "--report"]) == 0
    assert "자리는" not in capsys.readouterr().err
    monkeypatch.setattr(FakePipeline, "run", returns(*rows))
    assert cli.main([str(src)]) == 0
    assert "확인할 곳" not in capsys.readouterr().err
    monkeypatch.setattr(FakePipeline, "run", returns(rows[0]))
    assert cli.main([str(src)]) == 0
    assert "확인할 곳 1곳: 화자 1명\n" in capsys.readouterr().err  # 들어 볼 자리가 없으면 보고서를 권하지 않는다


unsure_number = returns(("화자1", "삼백이십"), ("화자2", "네"), sure=0.3)


def test_unsure_places_are_heard_again_for_the_report(tmp_path, fake_models, monkeypatch, capsys):
    heard = []
    monkeypatch.setattr(FakePipeline, "run", unsure_number)
    monkeypatch.setattr(FakePipeline, "transcribe_clips", lambda self, clips, options: heard.append(len(clips)) or [[Word("삼백이", 0.0, 1.0)]])
    src = touch(tmp_path / "a.wav")
    assert cli.main([str(src)]) == 0
    assert heard == []  # 보여 줄 보고서가 없으면 시간을 쓰지 않는다
    assert cli.main([str(src), "--report"]) == 0
    assert heard == [1]
    page = (tmp_path / REPORT_NAME).read_text(encoding="utf-8")
    assert "삼백이십" in page and "삼백이<" in page
    assert "삼백이십" in src.with_suffix(".txt").read_text(encoding="utf-8")  # 대본은 고치지 않는다
    err = capsys.readouterr().err
    assert "다르게 들린 숫자 1" in err and "한 번 더 듣기" in err


def test_words_heard_again_are_spelled_by_the_terms_too(tmp_path, fake_models, monkeypatch):
    monkeypatch.setattr(FakePipeline, "run", returns(("화자1", "푸른가구"), ("화자2", "네"), sure=0.3))
    monkeypatch.setattr(FakePipeline, "transcribe_clips", lambda self, clips, options: [[Word("푸른", 0.0, 0.5), Word("가고", 0.5, 1.0)]])
    terms = tmp_path / "terms.txt"
    terms.write_text("푸른가구 = 푸른 가고\n", encoding="utf-8")
    assert cli.main([str(touch(tmp_path / "a.wav")), "--report", "--terms", str(terms)]) == 0
    assert "다르게 들린" not in (tmp_path / REPORT_NAME).read_text(encoding="utf-8")


def test_failing_to_hear_again_keeps_the_transcript_and_the_report(tmp_path, fake_models, monkeypatch, capsys):
    monkeypatch.setattr(FakePipeline, "run", unsure_number)
    monkeypatch.setattr(FakePipeline, "transcribe_clips", lambda *a: (_ for _ in ()).throw(RuntimeError("out of memory")))
    folder = touch(tmp_path / "in" / "a.wav").parent
    assert cli.main([str(folder)]) == 0
    assert (folder / "a.txt").is_file() and "자신 없는 숫자" in (folder / REPORT_NAME).read_text(encoding="utf-8")
    assert "한 번 더 듣지 못했습니다" in capsys.readouterr().err


class Runs:
    """녹음마다 정해 둔 일을 차례로 하는 가짜 변환. 문제(예외)면 올리고, 부를 것이면 부른 뒤 평소처럼 변환한다."""

    def __init__(self, monkeypatch, *steps):
        self.steps, self.count = list(steps), 0
        monkeypatch.setattr(FakePipeline, "run", lambda pipeline, audio, options, progress=None: self.next())

    def next(self):
        step = self.steps[self.count] if self.count < len(self.steps) else None
        self.count += 1
        if isinstance(step, BaseException):
            raise step
        if step is not None:
            step()
        return result(("화자1", f"{self.count}번째 삼백이십"), ("화자2", "네"), sure=0.3)


def three(tmp_path):
    return [touch(tmp_path / f"{name}.wav") for name in "abc"][0].parent


def page_in(folder):
    return (folder / REPORT_NAME).read_text(encoding="utf-8")


def test_the_report_is_saved_after_every_recording(tmp_path, fake_models, monkeypatch):
    seen = []
    Runs(monkeypatch, None, lambda: seen.append(page_in(tmp_path)))
    assert cli.main([str(three(tmp_path))]) == 0
    assert "3개 가운데 1개까지" in seen[0] and 'href="a.txt"' in seen[0]
    assert "가운데" not in page_in(tmp_path) and 'href="c.txt"' in page_in(tmp_path)


def test_stopping_keeps_what_is_done_and_tells_how_to_go_on(tmp_path, fake_models, monkeypatch, capsys):
    Runs(monkeypatch, None, KeyboardInterrupt())
    assert cli.main([str(three(tmp_path))]) == 130
    assert (tmp_path / "a.txt").is_file() and "3개 가운데 1개까지" in page_in(tmp_path)
    err = capsys.readouterr().err
    assert "멈췄습니다" in err and "3개 가운데 1개" in err and "--resume" in err


def test_going_on_converts_only_the_rest_and_keeps_the_places_to_check(tmp_path, fake_models, monkeypatch, capsys):
    Runs(monkeypatch, None, KeyboardInterrupt())
    cli.main([str(three(tmp_path))])
    rest = Runs(monkeypatch)
    assert cli.main([str(tmp_path), "--resume"]) == 0
    assert rest.count == 2
    page = page_in(tmp_path)
    assert "3 / 3개" in page.replace("<small>", "").replace("</strong>", "") and page.count('data-v="다르게 들린 숫자"') == 3
    assert "이미 끝난 녹음 1개는 건너뜁니다" in capsys.readouterr().err


def test_stopping_again_does_not_lose_recordings_that_come_later(tmp_path, fake_models, monkeypatch):
    three(tmp_path)
    (tmp_path / "c.txt").write_text("[00:00:00 - 00:00:01] 화자1: 전에 변환함\n", encoding="utf-8")
    Runs(monkeypatch, KeyboardInterrupt())
    assert cli.main([str(tmp_path), "--resume"]) == 130
    assert 'href="c.txt"' in page_in(tmp_path)


def test_nothing_left_to_do_loads_no_models(tmp_path, fake_models, monkeypatch, capsys):
    cli.main([str(three(tmp_path))])
    FakePipeline.created, before = 0, page_in(tmp_path)
    assert cli.main([str(tmp_path), "--resume"]) == 0
    assert FakePipeline.created == 0 and page_in(tmp_path) == before
    assert "모두 끝나" in capsys.readouterr().err


def test_going_on_after_converting_everything_anew_does_not_stop_at_old_transcripts(tmp_path, fake_models, monkeypatch):
    # 모두 다시 변환하다 멈추면 b, c에는 전에 만든 대본이 있다. 대본이 있다고 끝난 것으로 보면 옛 대본이 섞인다
    cli.main([str(three(tmp_path))])
    Runs(monkeypatch, None, KeyboardInterrupt())
    cli.main([str(tmp_path)])
    rest = Runs(monkeypatch)
    assert cli.main([str(tmp_path), "--resume"]) == 0
    assert rest.count == 2


def test_failures_and_missing_speakers_are_tried_again(tmp_path, fake_models, monkeypatch):
    three(tmp_path)
    (tmp_path / "a.txt").write_text("[00:00:00 - 00:00:01] 화자 미확인: 네\n", encoding="utf-8")
    Runs(monkeypatch, None, ValueError("읽을 수 없음"))
    assert cli.main([str(tmp_path), "--resume"]) == 1
    rest = Runs(monkeypatch)
    assert cli.main([str(tmp_path), "--resume"]) == 0
    assert rest.count == 1 and (tmp_path / "b.txt").is_file()


def test_going_on_works_without_a_report(tmp_path, fake_models, monkeypatch):
    three(tmp_path)
    (tmp_path / "a.txt").write_text("[00:00:00 - 00:00:01] 화자1: 네\n", encoding="utf-8")
    rest = Runs(monkeypatch)
    assert cli.main([str(tmp_path), "--resume", "--no-report"]) == 0
    assert rest.count == 2 and not (tmp_path / REPORT_NAME).exists()


def test_a_file_cut_off_while_saving_does_not_replace_the_old_one(tmp_path, monkeypatch):
    from wav2txt.files import write_whole

    path = tmp_path / "대본.txt"
    write_whole(path, "처음")
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    with pytest.raises(OSError):
        write_whole(path, "다음")
    assert path.read_text(encoding="utf-8") == "처음" and [f.name for f in tmp_path.iterdir()] == ["대본.txt"]
