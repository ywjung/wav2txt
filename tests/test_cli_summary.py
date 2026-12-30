"""wav2txt --summary: 변환하면서 요약도 만들고, 이미 있는 대본 TXT만 요약하기도 한다."""

import os
import threading
import time
import unicodedata
from pathlib import Path

import pytest
from fake_ollama import LOCAL
from test_cli_batch import FakePipeline, fake_models, returns, touch  # noqa: F401  fake_models는 픽스처

from wav2txt import cli
from wav2txt.cli import REPORT_NAME


@pytest.fixture
def summary_env(monkeypatch, ollama, fake_models):  # noqa: F811
    monkeypatch.setenv("WAV2TXT_OLLAMA_URL", ollama.url)
    return ollama


def test_summary_is_saved_beside_the_transcript(tmp_path, summary_env, capsys):
    a, b = touch(tmp_path / "a.wav"), touch(tmp_path / "b.wav")
    assert cli.main([str(a), str(b), "--summary", "-o", str(tmp_path / "out")]) == 0
    assert "납품은 금요일" in (tmp_path / "out" / "a.요약.txt").read_text(encoding="utf-8")
    assert (tmp_path / "out" / "a.txt").is_file() and (tmp_path / "out" / "b.요약.txt").is_file()
    assert "화자1: 16000" in summary_env.chats[0]["messages"][-1]["content"]
    assert f"요약({LOCAL})" in capsys.readouterr().err


def test_without_the_option_nothing_is_sent(tmp_path, summary_env):
    assert cli.main([str(touch(tmp_path / "a.wav"))]) == 0
    assert summary_env.chats == [] and not (tmp_path / "a.요약.txt").exists()


def test_choosing_a_model_is_enough_to_ask_for_a_summary(tmp_path, summary_env):
    assert cli.main([str(touch(tmp_path / "a.wav")), "--summary-model", "small"]) == 0
    assert summary_env.chats[0]["model"] == "small:latest"


def test_unusable_model_stops_before_the_long_conversion(tmp_path, summary_env, capsys):
    src = touch(tmp_path / "a.wav")
    assert cli.main([str(src), "--summary-model", "nothing:1b"]) == 2
    assert cli.main([str(src), "--summary", "--ollama-url", "http://192.168.0.5:11434"]) == 2
    summary_env.close()
    assert cli.main([str(src), "--summary"]) == 2
    assert FakePipeline.created == 0
    err = capsys.readouterr().err
    assert "ollama pull nothing:1b" in err and "이 컴퓨터(127.0.0.1)의 Ollama만" in err and "Ollama를 켠 뒤" in err


def test_failed_summary_keeps_the_transcript(tmp_path, summary_env, capsys):
    a, b = touch(tmp_path / "a.wav"), touch(tmp_path / "b.wav")
    summary_env.refusal = (500, "out of memory")
    assert cli.main([str(a), str(b), "--summary"]) == 1
    assert a.with_suffix(".txt").is_file() and b.with_suffix(".txt").is_file()
    assert not (tmp_path / "a.요약.txt").exists()
    err = capsys.readouterr().err
    assert "out of memory" in err and "성공 2개" in err and "요약 실패 2개" in err


def test_silent_recording_has_nothing_to_summarize(tmp_path, summary_env, monkeypatch, capsys):
    monkeypatch.setattr(FakePipeline, "run", returns())
    assert cli.main([str(touch(tmp_path / "a.wav")), "--summary"]) == 0
    assert summary_env.chats == [] and not (tmp_path / "a.요약.txt").exists()
    assert "요약은 만들지 않습니다" in capsys.readouterr().err


def test_summaries_and_their_model_load_are_in_the_report(tmp_path, summary_env):
    summary_env.last = {"done": True, "done_reason": "stop", "load_duration": 3_700_000_000}
    folder = touch(tmp_path / "in" / "a.wav").parent
    assert cli.main([str(folder), "--summary"]) == 0
    page = (folder / REPORT_NAME).read_text(encoding="utf-8")
    assert "납품은 금요일" in page and "처음 모델 불러오기" in page and "3.7" in page and LOCAL in page
    summary_env.refusal = (500, "out of memory")
    assert cli.main([str(folder), "--summary"]) == 1
    page = (folder / REPORT_NAME).read_text(encoding="utf-8")
    assert "요약 실패" in page and "out of memory" in page and "납품은 금요일" not in page


def test_going_on_makes_only_the_summary_that_is_missing(tmp_path, summary_env, monkeypatch, capsys):
    folder = touch(tmp_path / "a.wav").parent
    touch(folder / "b.wav")
    monkeypatch.setattr(FakePipeline, "run", returns(("화자1", "의자 세 개요"), ("화자2", "네"), sure=0.3))
    summary_env.refusal = (500, "out of memory")
    assert cli.main([str(folder), "--summary"]) == 1
    summary_env.refusal, asked = None, len(summary_env.chats)
    monkeypatch.setattr(FakePipeline, "run", lambda *a, **k: pytest.fail("다시 받아썼다"))
    (folder / "b.txt").write_text((folder / "b.txt").read_text(encoding="utf-8").replace("의자", "책상"), encoding="utf-8")  # 사람이 고친 대본
    assert cli.main([str(folder), "--summary", "--resume"]) == 0
    assert len(summary_env.chats) == asked + 2 and "책상" in summary_env.chats[-1]["messages"][-1]["content"]
    page = (folder / REPORT_NAME).read_text(encoding="utf-8")
    assert "요약 실패" not in page and page.count("납품은 금요일") >= 2 and "다르게 들린" in page
    assert cli.main([str(folder), "--summary", "--resume"]) == 0
    assert len(summary_env.chats) == asked + 2


def test_every_recording_is_converted_before_the_first_summary(tmp_path, summary_env, monkeypatch, capsys):
    # 다른 프로그램이 Ollama를 쓰고 있으면 요약이 오래 기다린다. 그동안 다음 녹음을 변환하지 못했다
    folder = touch(tmp_path / "a.wav").parent
    touch(folder / "b.wav")
    write, seen = cli.write_summary, []
    monkeypatch.setattr(cli, "write_summary", lambda *a: seen.append((folder / "b.txt").is_file()) or write(*a))
    assert cli.main([str(folder), "--summary"]) == 0
    assert seen == [True, True]
    err = capsys.readouterr().err
    assert "이제 요약 2개를 만듭니다" in err and "[2/2] b.wav · 요약(" in err


def test_stopping_while_summarizing_tells_how_far_it_got(tmp_path, summary_env, monkeypatch, capsys):
    folder = touch(tmp_path / "a.wav").parent
    touch(folder / "b.wav")
    write, steps = cli.write_summary, iter([None, KeyboardInterrupt()])

    def stop_at_the_second(*args):
        if step := next(steps):
            raise step
        return write(*args)

    monkeypatch.setattr(cli, "write_summary", stop_at_the_second)
    assert cli.main([str(folder), "--summary"]) == 130
    assert "2개 가운데 대본 2개 · 요약 1개를 마쳤습니다" in capsys.readouterr().err
    assert "요약은 2개 가운데 1개까지" in (folder / REPORT_NAME).read_text(encoding="utf-8")
    monkeypatch.setattr(cli, "write_summary", write)
    monkeypatch.setattr(FakePipeline, "run", lambda *a, **k: pytest.fail("다시 받아썼다"))
    assert cli.main([str(folder), "--summary", "--resume"]) == 0
    assert len(summary_env.chats) == 2 and "까지" not in (folder / REPORT_NAME).read_text(encoding="utf-8")


def test_numbers_only_the_summary_has_are_told_after_it(tmp_path, summary_env, capsys):
    summary_env.parts = ["[한눈에 보기]\n의자 37개를 주문함\n"]
    assert cli.main([str(touch(tmp_path / "a.wav")), "--summary"]) == 0
    lines = [line for line in capsys.readouterr().err.splitlines() if "확인할 곳" in line]
    assert len(lines) == 2 and "화자 1명" in lines[0] and "요약에만 있는 숫자 1" in lines[1] and "화자 1명" not in lines[1]


def test_an_old_summary_is_not_taken_for_the_new_transcript(tmp_path, summary_env, monkeypatch):
    # 모두 다시 변환하다 요약 전에 멈추면, 보고서가 없을 때는 전에 만든 요약이 새 대본의 것으로 보였다
    folder = touch(tmp_path / "a.wav").parent
    assert cli.main([str(folder), "--summary", "--no-report"]) == 0
    old = (folder / "a.요약.txt").stat().st_mtime - 10
    os.utime(folder / "a.요약.txt", (old, old))
    write = cli.write_summary
    monkeypatch.setattr(cli, "write_summary", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert cli.main([str(folder), "--summary", "--no-report"]) == 130
    monkeypatch.setattr(cli, "write_summary", write)
    assert cli.main([str(folder), "--summary", "--no-report", "--resume"]) == 0
    assert len(summary_env.chats) == 2
    assert cli.main([str(folder), "--summary", "--no-report", "--resume"]) == 0
    assert len(summary_env.chats) == 2


def test_waiting_for_a_busy_ollama_is_told(tmp_path, summary_env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FIRST_NOTICE", 0.05)
    summary_env.busy = threading.Event()
    threading.Timer(0.4, summary_env.busy.set).start()
    assert cli.main([str(touch(tmp_path / "a.wav")), "--summary"]) == 0
    assert "아직 답하지 않습니다" in capsys.readouterr().err


def test_nothing_is_told_once_the_answer_has_begun(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FIRST_NOTICE", 0.05)

    class Slow:
        model = "느린 모델"

        def summarize(self, transcript, on_text, timings):
            time.sleep(0.15)
            on_text("요")
            self.waiting = capsys.readouterr().err.count("아직 답하지")
            time.sleep(0.3)
            return "요약"

    slow = Slow()
    cli.write_summary(slow, "대본", tmp_path / "a.요약.txt")
    assert slow.waiting >= 1 and "아직 답하지" not in capsys.readouterr().err


def test_going_on_with_transcripts_summarizes_only_the_rest(tmp_path, summary_env):
    a, b = transcript(tmp_path / "a.txt"), transcript(tmp_path / "b.txt")
    (tmp_path / "a.요약.txt").write_text("전에 만든 요약", encoding="utf-8")
    assert cli.main([str(a), str(b), "--summary", "--resume"]) == 0
    assert len(summary_env.chats) == 1 and (tmp_path / "a.요약.txt").read_text(encoding="utf-8") == "전에 만든 요약"
    assert cli.main([str(a), str(b), "--summary", "--resume"]) == 0
    assert len(summary_env.chats) == 1


def transcript(path, text="[00:00:00 - 00:00:01] 고객: 금요일이요\n", encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return path


def test_existing_transcripts_are_summarized_without_loading_the_speech_models(tmp_path, summary_env, monkeypatch):
    monkeypatch.setattr(cli, "find_models", lambda *a: pytest.fail("받아쓰기 모델을 찾았다"))
    a, b = transcript(tmp_path / "a.txt"), transcript(tmp_path / "b.txt", encoding="utf-8-sig")
    assert cli.main([str(a), str(b), "--summary"]) == 0
    assert FakePipeline.created == 0
    assert (tmp_path / "a.요약.txt").is_file() and (tmp_path / "b.요약.txt").is_file()
    assert a.read_text(encoding="utf-8").endswith("금요일이요\n")  # 대본은 그대로
    assert "<대본>\n고객: 금요일이요\n</대본>" in summary_env.chats[1]["messages"][-1]["content"]
    # '*.txt'로 다시 돌려도 앞서 만든 요약은 요약하지 않는다 (맥이 풀어 쓴 한글 이름으로 줄 때도)
    again = [str(tmp_path / unicodedata.normalize(form, "a.요약.txt")) for form in ("NFC", "NFD")]
    if not Path(again[1]).exists():  # 맥은 두 이름을 같은 파일로 보지만 Linux에서는 맥에서 옮겨 온 다른 파일이다
        transcript(Path(again[1]))
    assert cli.main([str(a), *again, "--summary"]) == 0
    assert len(summary_env.chats) == 3
    assert cli.main([again[0], "--summary"]) == 2


def test_output_of_a_transcript_summary(tmp_path, summary_env):
    a = transcript(tmp_path / "a.txt")
    assert cli.main([str(a), "--summary", "-o", str(tmp_path / "정리.txt")]) == 0
    assert (tmp_path / "정리.txt").is_file()
    assert cli.main([str(a), "--summary", "-o", f"{tmp_path / 'out'}/"]) == 0
    assert (tmp_path / "out" / "a.요약.txt").is_file()


def test_bad_transcript_inputs_are_explained(tmp_path, summary_env, capsys):
    a, wav = transcript(tmp_path / "a.txt"), touch(tmp_path / "b.wav")
    assert cli.main([str(a), str(wav), "--summary"]) == 2
    assert cli.main([str(a)]) == 2
    assert cli.main([str(tmp_path / "없음.txt"), "--summary"]) == 2
    assert cli.main([str(a), "--summary", "-o", str(a)]) == 2
    old = transcript(tmp_path / "old.txt", encoding="cp949")
    assert cli.main([str(old), str(a), "--summary"]) == 1
    assert (tmp_path / "a.요약.txt").is_file()
    err = capsys.readouterr().err
    assert "따로 실행하세요" in err and "--summary를 붙이세요" in err and "입력 파일이 없습니다" in err
    assert "덮어씁니다" in err and "UTF-8" in err


def test_summary_does_not_overwrite_another_transcript(tmp_path, summary_env, capsys):
    # 'a.요약.wav'의 대본과 'a.wav'의 요약은 같은 파일 이름이 된다
    assert cli.main([str(touch(tmp_path / "a.wav")), str(touch(tmp_path / "a.요약.wav")), "--summary"]) == 2
    assert "겹칩니다" in capsys.readouterr().err and FakePipeline.created == 0


def test_doctor_reports_the_summary_model(monkeypatch, ollama, tmp_path):
    monkeypatch.setattr(cli, "block_network", lambda: None)
    monkeypatch.setattr(cli, "find_models", lambda *a: object())
    monkeypatch.setenv("WAV2TXT_OLLAMA_URL", ollama.url)

    def report(*args):
        lines = []
        code = cli.doctor(cli.build_parser().parse_args(["--doctor", "--model-dir", str(tmp_path), *args]), out=lines.append)
        return code, next(line for line in lines if line.startswith("요약"))

    code, line = report()
    assert LOCAL in line and "쓸 수 있습니다" in line
    ollama.close()
    stopped, line = report()  # 요약은 골라 쓰는 기능이라, Ollama가 없어도 환경 점검은 통과한다
    assert stopped == code and "Ollama를 켠 뒤" in line
