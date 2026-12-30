"""변환하는 동안 맥이 저절로 잠들지 않게 한다. 배터리로 쓰면 1분 만에 잠드는 설정이라 긴 변환이 멈출 수 있었다."""

import os
import re
import subprocess
import sys
import time

import pytest
from fake_ollama import SUMMARY
from test_cli_batch import FakePipeline, fake_models, result, touch  # noqa: F401  fake_models는 픽스처
from test_ui_server import request, server, start_summary, summary_server, wait_summary, wav_bytes  # noqa: F401  픽스처들

from wav2txt import awake, cli


class Keeper:
    """caffeinate 대신, 지금 몇이 깨워 두고 있는지 센다."""

    now = 0
    commands: list = []

    def __init__(self, command, **more):
        Keeper.now += 1
        Keeper.commands.append(command)

    def terminate(self):
        Keeper.now -= 1

    def wait(self):
        pass


@pytest.fixture
def keeper(monkeypatch):
    monkeypatch.setattr(Keeper, "now", 0)
    monkeypatch.setattr(Keeper, "commands", [])
    monkeypatch.setattr(awake, "Popen", Keeper)
    return Keeper


def eventually(check):
    for _ in range(100):
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(sys.platform != "darwin", reason="맥에만 있는 기능")
def test_a_mac_is_really_kept_awake_only_meanwhile():
    def held():
        shown = subprocess.run(["/usr/bin/pmset", "-g", "assertions"], capture_output=True, text=True).stdout
        return re.search(rf"PreventUserIdleSystemSleep.*\n?.*on behalf of.*\b{os.getpid()}\b", shown) is not None

    with awake.stay_awake():
        assert eventually(held)
    assert eventually(lambda: not held())


def test_a_program_that_dies_does_not_leave_the_mac_awake(keeper):
    with awake.stay_awake():
        (command,) = keeper.commands
    assert command[command.index("-w") + 1] == str(os.getpid())  # 이 프로그램이 끝나면 caffeinate도 끝난다


def test_an_error_lets_it_sleep_again(keeper):
    with pytest.raises(ValueError), awake.stay_awake():
        raise ValueError
    assert keeper.commands and keeper.now == 0


def test_a_computer_without_the_tool_just_works(monkeypatch):
    monkeypatch.setattr(awake, "Popen", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    with awake.stay_awake():
        pass


def test_the_command_keeps_it_awake_until_the_last_summary(tmp_path, fake_models, ollama, keeper, monkeypatch):  # noqa: F811
    seen, write = [], cli.write_summary
    monkeypatch.setattr(FakePipeline, "run", lambda *a, **k: seen.append(keeper.now) or result(("화자1", "네")))
    monkeypatch.setattr(cli, "write_summary", lambda *a: seen.append(keeper.now) or write(*a))
    src = touch(tmp_path / "a.wav")
    assert cli.main([str(src), "--summary", "--ollama-url", ollama.url]) == 0
    assert cli.main([str(src.with_suffix(".txt")), "--summary", "--ollama-url", ollama.url]) == 0
    assert seen == [1, 1, 1] and keeper.now == 0


def test_the_web_page_keeps_it_awake_while_converting(server, keeper):  # noqa: F811
    base, pipeline = server
    seen, run = [], pipeline.run
    pipeline.run = lambda *a, **k: seen.append(keeper.now) or run(*a, **k)
    request(base + "/api/jobs", data=wav_bytes(), headers={"X-Filename": "a.wav"})
    assert eventually(lambda: seen == [1] and keeper.now == 0)


def test_the_web_page_keeps_it_awake_while_summarizing(summary_server, keeper):  # noqa: F811
    base, _ = summary_server
    _, started = start_summary(base)
    assert wait_summary(base, started["id"])["text"] == "".join(SUMMARY).strip()
    assert eventually(lambda: len(keeper.commands) == 1 and keeper.now == 0)
