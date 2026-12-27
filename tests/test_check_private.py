"""push 전 개인정보 검사(scripts/check_private.py). 걸려야 할 글자는 이 파일이 걸리지 않게 나눠 적는다."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_private.py"
CALL = "지난주에 주문한 하늘색 책꽂이가 아직 도착하지 않아서 전화드렸어요"  # 지어낸 통화

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git이 없다")


def git(repo, *args, **kwargs):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo, capture_output=True, text=True, check=True, **kwargs,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """원격 저장소에 한 번 push한 저장소와, git이 무시하는 통화 대본."""
    git(tmp_path, "init", "-q", "--bare", "remote.git")
    here = tmp_path / "here"
    here.mkdir()
    git(here, "init", "-q", "-b", "main")
    (here / ".gitignore").write_text("samples/\n", encoding="utf-8")
    calls = here / "samples" / "통화"
    calls.mkdir(parents=True)
    (calls / "비밀 이름.txt").write_text(f"[00:00:01 - 00:00:05] 고객: {CALL}\n상담원: 무엇을 도와드릴까요?\n", encoding="utf-8")
    commit(here, "처음", **{"README.md": "안내\n"})
    git(here, "remote", "add", "origin", "../remote.git")
    git(here, "push", "-q", "origin", "main")
    return here


def commit(repo, message, **files):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)


def check(repo, *args, stdin=""):
    done = subprocess.run([sys.executable, str(SCRIPT), "--root", str(repo), *args], input=stdin, capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


def pushing(repo):
    """git이 pre-push 훅에 알려 주는 줄로 검사한다."""
    return check(repo, "--pre-push", "origin", stdin=f"refs/heads/main {git(repo, 'rev-parse', 'HEAD')} refs/heads/main {'0' * 40}\n")


@pytest.mark.parametrize(("kind", "secret"), [
    ("전화번호", "010-" + "9876-5432"),
    ("전화번호", "02) " + "345-6789"),
    ("전화번호", "0109876" + "5432"),
    ("주민등록번호", "900101-" + "1234567"),
    ("사업자등록번호", "123-45-" + "67890"),
    ("카드 번호", "1234-5678-" + "9012-3456"),
    ("이메일", "hong" + "@naver.com"),
    ("홈 폴더 경로", "/Users/" + "gildong/works"),
    ("홈 폴더 경로", "C:\\Users\\" + "gildong\\works"),
    ("토큰", "hf_" + "a1B2" * 8),
    ("토큰", "ghp_" + "a1B2" * 9),
    ("토큰", "-----BEGIN RSA " + "PRIVATE KEY-----"),
])
def test_personal_data_stops_the_push_without_being_printed(repo, kind, secret):
    assert pushing(repo)[0] == 0
    commit(repo, "예시 추가", **{"docs/guide.md": f"첫 줄\n연락처: {secret} 입니다\n"})
    code, said = pushing(repo)
    assert code == 1 and f"docs/guide.md:2 {kind}" in said
    assert secret not in said


@pytest.mark.parametrize("fine", [
    "010-1234-5678", "t@example.com", "/Users/…/wav2txt", "~/wav2txt", "sha256:0109876" + "5432ab", "2026-12-26 10:20:30", "Co-Authored-By: C <noreply@anthropic.com>",
])
def test_examples_are_not_mistaken_for_personal_data(repo, fine):
    commit(repo, "예시 추가", **{"docs/guide.md": f"{fine}\n"})
    assert pushing(repo)[0] == 0


@pytest.mark.parametrize("copied", [CALL, "주문한 하늘색, 책꽂이가!", "주문한\n하늘색 책꽂이가"])
def test_words_of_a_real_call_stop_the_push(repo, copied):
    commit(repo, "테스트 추가", **{"tests/test_x.py": f'ROWS = ["{copied}"]\n'})
    code, said = pushing(repo)
    assert code == 1 and "tests/test_x.py:1 통화 대본과 같은 말" in said
    assert "하늘색" not in said and "비밀 이름" not in said


def test_set_phrases_and_public_recordings_may_be_quoted(repo):
    public = repo / "samples" / "testsets" / "ko-2spk"
    public.mkdir(parents=True)
    (public / "reference.txt").write_text(f"화자1: {CALL}\n", encoding="utf-8")
    commit(repo, "예시 추가", **{"README.md": f"무엇을 도와드릴까요?\n{CALL}\n"})
    assert pushing(repo)[0] == 0


def test_what_a_later_commit_took_out_is_still_in_the_history(repo):
    phone = "010-" + "9876-5432"
    commit(repo, "예시 추가", **{"a.md": phone})
    commit(repo, "예시 빼기", **{"a.md": "없음"})
    code, said = pushing(repo)
    assert code == 1 and "a.md:1 전화번호" in said and "앞선 커밋" in said
    git(repo, "push", "-q", "origin", "main")
    assert pushing(repo)[0] == 0  # 이미 올라간 것은 막아도 늦었다


def test_commit_messages_and_file_names_are_checked_too(repo):
    commit(repo, "고객 010-" + "9876-5432 통화에서 찾은 문제")
    code, said = pushing(repo)
    assert code == 1 and "커밋 메시지" in said and "9876" not in said
    git(repo, "commit", "-q", "--amend", "--allow-empty", "-m", "고침")
    commit(repo, "그림", **{"img/" + "010-" + "9876-5432.md": "x"})
    code, said = pushing(repo)
    assert code == 1 and "파일 이름" in said and "9876" not in said


def test_pictures_are_left_for_a_person_to_look_at(repo):
    commit(repo, "그림", **{"docs/a.png": b"\x89PNG\r\n\x00\x00"})
    code, said = pushing(repo)
    assert code == 0 and "docs/a.png" in said and "직접" in said


def test_without_transcripts_it_says_what_was_not_compared(repo):
    shutil.rmtree(repo / "samples")
    code, said = check(repo)
    assert code == 0 and "통화 대본이 없어" in said


def test_deleting_a_branch_has_nothing_to_check(repo):
    assert check(repo, "--pre-push", "origin", stdin=f"(delete) {'0' * 40} refs/heads/old {'1' * 40}\n")[0] == 0


def test_git_runs_the_check_by_itself(repo):
    for name in ("scripts/check_private.py", ".githooks/pre-push"):
        (repo / name).parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / name, repo / name)
    git(repo, "config", "core.hooksPath", ".githooks")
    commit(repo, "예시 추가", **{"a.md": "010-" + "9876-5432"})
    push = ["git", "push", "origin", "main"]
    stopped = subprocess.run(push, cwd=repo, capture_output=True, text=True)
    assert stopped.returncode != 0 and "a.md:1 전화번호" in stopped.stderr
    git(repo, "reset", "-q", "--hard", "HEAD~1")
    commit(repo, "괜찮은 것", **{"b.md": "안녕"})
    assert subprocess.run(push, cwd=repo, capture_output=True, text=True).returncode == 0
