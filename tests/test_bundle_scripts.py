"""번들 이름·플랫폼 기록과 설치 스크립트의 사전 점검 (--check). uname·nvidia-smi는 가짜 명령으로 흉내 낸다."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_prepare_bundle():
    spec = importlib.util.spec_from_file_location("prepare_bundle", ROOT / "scripts" / "prepare_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_name_carries_the_platform():
    pb = load_prepare_bundle()
    mac = {"os": "darwin", "machine": "arm64", "python": "3.12", "cuda": None}
    linux = {"os": "linux", "machine": "x86_64", "python": "3.12", "cuda": "13.2"}
    assert pb.bundle_name(mac) == "wav2txt-bundle-macos-arm64-py3.12"
    assert pb.bundle_name(linux) == "wav2txt-bundle-linux-x86_64-cu13-py3.12"
    assert pb.MIN_LINUX_DRIVER["13"].startswith("580.")


def test_models_lock_pins_every_model_and_download_uses_it(tmp_path, monkeypatch):
    import huggingface_hub

    pb = load_prepare_bundle()
    pinned = pb.read_lock()
    assert set(pinned) == set(pb.MODELS) and all(len(sha) == 40 for sha in pinned.values())

    got = []

    class NoApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id):
            raise AssertionError("고정 버전이 있으면 최신 버전을 묻지 않는다")

    monkeypatch.setattr(huggingface_hub, "HfApi", NoApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision, **kw: got.append((repo_id, revision)))
    revisions = pb.download_models(tmp_path, None, pinned)
    assert {r for _, r in got} == set(pinned.values())
    assert json.loads((tmp_path / "REVISIONS.json").read_text(encoding="utf-8")) == revisions


def test_platform_info_matches_this_computer():
    info = load_prepare_bundle().platform_info()
    assert info["os"] == sys.platform and info["python"] == f"{sys.version_info[0]}.{sys.version_info[1]}"


def fake_command(bin_dir: Path, name: str, output: str | None) -> None:
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + (f"printf '%s\\n' {output}\n" if output is not None else "exit 1\n"))
    path.chmod(0o755)


def run_check(tmp_path, platform, uname=None, driver=None, env=None):
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    shutil.copy(ROOT / "scripts" / "install_offline.sh", bundle / "install_offline.sh")
    (bundle / "PYTHON_VERSION").write_text(f"{sys.version_info[0]}.{sys.version_info[1]}\n")
    (bundle / "PLATFORM.json").write_text(json.dumps(platform))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    if uname:  # uname -s / uname -m 흉내
        (bin_dir / "uname").write_text(f'#!/bin/sh\ncase "$1" in -s) echo {uname[0]};; -m) echo {uname[1]};; esac\n')
        (bin_dir / "uname").chmod(0o755)
    if driver is not None:
        fake_command(bin_dir, "nvidia-smi", driver)
    path = f"{bin_dir}:/usr/bin:/bin"  # 실제 nvidia-smi가 있는 컴퓨터에서도 가짜만 보이게 한다
    full_env = {"PATH": path, "HOME": str(tmp_path), "PYTHON": sys.executable, **(env or {})}
    return subprocess.run(
        ["bash", str(bundle / "install_offline.sh"), "--check"],
        capture_output=True, text=True, env=full_env, stdin=subprocess.DEVNULL,
    )


LINUX_CUDA = {"os": "linux", "machine": "x86_64", "python": "3.12", "cuda": "13.2", "min_driver": "580.65.06"}


def this_platform():
    return {"os": sys.platform, "machine": os.uname().machine, "python": "3.12", "cuda": None, "min_driver": None}


def test_matching_bundle_passes_the_check(tmp_path):
    proc = run_check(tmp_path, this_platform())
    assert proc.returncode == 0, proc.stderr
    assert "점검 통과" in proc.stdout


def test_bundle_for_another_platform_is_refused(tmp_path):
    other = {**this_platform(), "machine": "sparc64"}
    proc = run_check(tmp_path, other)
    assert proc.returncode == 1 and "sparc64" in proc.stderr


def test_linux_cuda_bundle_checks_the_driver(tmp_path):
    ok = run_check(tmp_path, LINUX_CUDA, uname=("Linux", "x86_64"), driver="590.44.01")
    assert ok.returncode == 0, ok.stderr
    assert "590.44.01" in ok.stdout

    old = run_check(tmp_path, LINUX_CUDA, uname=("Linux", "x86_64"), driver="550.54.15")
    assert old.returncode == 1 and "너무 오래" in old.stderr and "580.65.06" in old.stderr


def test_linux_cuda_bundle_without_gpu_needs_explicit_cpu_permission(tmp_path):
    refused = run_check(tmp_path, LINUX_CUDA, uname=("Linux", "x86_64"))
    assert refused.returncode == 1 and "WAV2TXT_ALLOW_CPU=1" in refused.stderr

    allowed = run_check(tmp_path, LINUX_CUDA, uname=("Linux", "x86_64"), env={"WAV2TXT_ALLOW_CPU": "1"})
    assert allowed.returncode == 0 and "CPU" in allowed.stdout


# ---------------------------------------------------------------- 설치 (작은 가짜 번들로 실제 설치)


def write_wheel(folder: Path, name: str, version: str, files: dict[str, str], scripts: tuple[str, ...] = ()) -> None:
    info = f"{name}-{version}.dist-info"
    entries = {
        **files,
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    if scripts:
        entries[f"{info}/entry_points.txt"] = "[console_scripts]\n" + "".join(f"{s} = {name}:main\n" for s in scripts)
    record = "".join(f"{path},,\n" for path in [*entries, f"{info}/RECORD"])
    with zipfile.ZipFile(folder / f"{name}-{version}-py3-none-any.whl", "w") as z:
        for path, text in {**entries, f"{info}/RECORD": record}.items():
            z.writestr(path, text)


def make_bundle(folder: Path, code: str) -> Path:
    """버전 번호는 늘 같고 내용(code)만 다른 번들."""
    for sub in ("wheels", "models", "licenses"):
        (folder / sub).mkdir(parents=True)
    write_wheel(folder / "wheels", "fakelib", "5.0.dev0", {"fakelib.py": f"CODE = {code!r}\n"})
    main = f"import fakelib\ndef main():\n    print('wav2txt', {code!r}, 'fakelib', fakelib.CODE)\n"
    write_wheel(folder / "wheels", "wav2txt", "0.1.0", {"wav2txt/__init__.py": main}, ("wav2txt", "wav2txt-ui"))
    (folder / "requirements.lock.txt").write_text("fakelib==5.0.dev0\n")
    (folder / "PYTHON_VERSION").write_text(f"{sys.version_info[0]}.{sys.version_info[1]}\n")
    (folder / "README.md").write_text("설명서\n", encoding="utf-8")
    shutil.copy(ROOT / "scripts" / "install_offline.sh", folder / "install_offline.sh")
    load_prepare_bundle().write_manifest(folder)
    return folder


def test_reinstalling_replaces_code_even_when_the_version_is_the_same(tmp_path):
    target = tmp_path / "installed"
    for code in ("old", "new"):
        bundle = make_bundle(tmp_path / code, code)
        proc = subprocess.run(
            ["bash", str(bundle / "install_offline.sh"), str(target)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHON": sys.executable},
        )
        assert proc.returncode == 0, proc.stderr
        (target / "terms.txt").touch()  # 사용자가 만든 사전과 남겨 둔 결과는 다시 설치해도 남는다
        (target / "results").mkdir(exist_ok=True)
        (target / "results" / "0123456789ab.json").touch()
        ran = subprocess.run([str(target / "bin" / "wav2txt")], capture_output=True, text=True)
        assert ran.stdout.split() == ["wav2txt", code, "fakelib", code]
    assert (target / "terms.txt").is_file() and (target / "results" / "0123456789ab.json").is_file()


def test_bundled_source_carries_the_commit(tmp_path):
    pb = load_prepare_bundle()
    pb.stage_source(tmp_path / "src-copy", "01bc8a3")
    package = tmp_path / "src-copy" / "src" / "wav2txt"
    assert (package / "_commit").read_text() == "01bc8a3\n"
    assert (package / "cli.py").is_file() and (tmp_path / "src-copy" / "pyproject.toml").is_file()
    assert not (ROOT / "src" / "wav2txt" / "_commit").exists()  # 개발 폴더에는 남기지 않는다


def test_source_commit_marks_uncommitted_changes(tmp_path):
    pb = load_prepare_bundle()
    assert pb.source_commit(tmp_path) is None  # git 저장소가 아니다

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a").write_text("1")
    git("add", "a")
    git("commit", "-qm", "first")
    clean = pb.source_commit(tmp_path)
    assert clean and "dirty" not in clean
    (tmp_path / "a").write_text("2")
    assert pb.source_commit(tmp_path) == f"{clean}-dirty"
    git("commit", "-qam", "second")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "new.py").write_text("1")  # git에 넣지 않은 새 파일도 번들에는 들어간다
    assert pb.source_commit(tmp_path).endswith("-dirty")


# ---------------------------------------------------------------- wav2txt --doctor


def doctor_lines(**kwargs):
    from wav2txt.cli import build_parser, doctor

    lines = []
    code = doctor(argparse.Namespace(**{**vars(build_parser().parse_args(["--doctor"])), "device": "cpu", **kwargs}), out=lines.append)
    return code, "\n".join(lines)


def test_doctor_reports_missing_models(tmp_path):
    code, text = doctor_lines(model_dir=str(tmp_path))
    assert code == 1
    assert "장치: CPU" in text and "모델: 찾지 못함" in text and "오프라인 설정: 적용됨" in text


@pytest.mark.skipif(not (ROOT / "models" / "cohere-transcribe-2.0").is_dir(), reason="모델이 없다")
def test_doctor_passes_with_models():
    code, text = doctor_lines(model_dir=str(ROOT / "models"))
    assert code == 0, text
    assert "결과: 사용할 수 있습니다" in text


def test_doctor_reports_terms(tmp_path, monkeypatch):
    monkeypatch.delenv("WAV2TXT_TERMS", raising=False)
    good = tmp_path / "terms.txt"
    good.write_text("S2B = 에스투비, 예스투비\n", encoding="utf-8")
    _, text = doctor_lines(model_dir=str(tmp_path), terms=str(good))
    assert f"용어 사전: {good} (틀린 표기 2개)" in text
    bad = tmp_path / "bad.txt"
    bad.write_text("S2B 에스투비\n", encoding="utf-8")
    _, text = doctor_lines(model_dir=str(tmp_path), terms=str(bad))
    assert "용어 사전: 오류" in text


def test_doctor_shows_which_code_is_installed(tmp_path, monkeypatch):
    from wav2txt import __version__

    monkeypatch.setattr("wav2txt.cli.COMMIT_FILE", tmp_path / "_commit")
    _, text = doctor_lines(model_dir=str(tmp_path))
    assert f"버전: wav2txt {__version__} (커밋 기록 없음)" in text
    (tmp_path / "_commit").write_text("01bc8a3\n")
    _, text = doctor_lines(model_dir=str(tmp_path))
    assert f"버전: wav2txt {__version__} (커밋 01bc8a3)" in text


# ---------------------------------------------------------------- 남의 파일을 지우지 않는다


def install(tmp_path, bundle, *args, cwd=None):
    return subprocess.run(
        ["bash", str(bundle / "install_offline.sh"), *args],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=cwd or tmp_path,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHON": sys.executable},
    )


def test_installing_into_the_bundle_itself_is_refused(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", "x")
    (bundle / "models" / "weights").write_text("4GB")
    proc = install(tmp_path, bundle, ".", cwd=bundle)
    assert proc.returncode == 1 and "번들 폴더" in proc.stderr
    assert (bundle / "models" / "weights").is_file()  # 전에는 복사할 원본인 models를 먼저 지웠다


@pytest.mark.parametrize("mine", ["models/mine.bin", "licenses/allowlist.toml", "README.md", "venv/pyvenv.cfg", "bin/wav2txt"])
def test_installing_over_someone_elses_folder_is_refused(mine, tmp_path):
    # 기본 설치 폴더가 ~/wav2txt라, 같은 이름으로 받아 둔 소스 폴더의 models·licenses를 지울 수 있었다
    bundle, target = make_bundle(tmp_path / "bundle", "x"), tmp_path / "wav2txt"
    (target / mine).parent.mkdir(parents=True)
    (target / mine).write_text("내 파일", encoding="utf-8")
    proc = install(tmp_path, bundle)
    assert proc.returncode == 1 and mine.split("/")[0] in proc.stderr
    assert (target / mine).read_text(encoding="utf-8") == "내 파일"
    assert not (target / ".wav2txt-install").exists()


def test_reinstalling_works_after_an_older_or_interrupted_install(tmp_path):
    bundle, target = make_bundle(tmp_path / "bundle", "x"), tmp_path / "wav2txt"
    target.mkdir()
    (target / "terms.txt").touch()  # 바꿀 파일과 겹치지 않는 파일은 있어도 된다
    assert install(tmp_path, bundle).returncode == 0
    (target / ".wav2txt-install").unlink()  # 표시를 남기지 않던 예전 설치: 실행 명령으로 알아본다
    assert install(tmp_path, bundle).returncode == 0
    shutil.rmtree(target / "bin")  # 설치하다 멈춤
    assert install(tmp_path, bundle).returncode == 0
    assert (target / "terms.txt").is_file()


def test_options_are_understood_in_any_order_and_unknown_ones_refused(tmp_path):
    bundle, target = make_bundle(tmp_path / "bundle", "x"), tmp_path / "new"
    checked = install(tmp_path, bundle, str(target), "--check")  # 전에는 --check를 무시하고 설치했다
    assert checked.returncode == 0 and "점검 통과" in checked.stdout and not target.exists()
    helped = install(tmp_path, bundle, "--help")
    assert helped.returncode == 0 and "--check" in helped.stdout
    for args in (["--chek"], [str(target), "other"]):
        assert install(tmp_path, bundle, *args).returncode == 2
    assert not target.exists()


def test_copying_models_onto_themselves_keeps_them(tmp_path):
    pb = load_prepare_bundle()
    models = tmp_path / "models"
    models.mkdir()
    (models / "REVISIONS.json").write_text(json.dumps({name: {"revision": "x"} for name in pb.MODELS}))
    (models / "weights").write_text("4GB")
    (models / ".DS_Store").write_text("Finder")
    (tmp_path / "link").symlink_to(tmp_path)
    assert set(pb.copy_models(models, tmp_path / "link" / "models")) == set(pb.MODELS)
    assert (models / "weights").is_file()  # 전에는 지운 뒤에 복사했다
    pb.copy_models(models, tmp_path / "bundle")
    assert (tmp_path / "bundle" / "weights").is_file() and not (tmp_path / "bundle" / ".DS_Store").exists()


def test_rebuilding_a_bundle_drops_old_wheels(tmp_path, monkeypatch):
    pb = load_prepare_bundle()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "wav2txt-0.0.9-py3-none-any.whl").touch()  # 남으면 설치가 실패하고, 라이선스를 점검하지 않은 패키지가 섞인다
    monkeypatch.setattr(pb, "run", lambda cmd, **kw: (wheels / "wav2txt-0.1.0-py3-none-any.whl").touch())
    pb.collect_wheels(wheels, tmp_path / "requirements.txt", None)
    assert [w.name for w in wheels.iterdir()] == ["wav2txt-0.1.0-py3-none-any.whl"]


def test_finder_files_do_not_break_the_manifest(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", "x")
    (bundle / ".DS_Store").write_text("1")
    load_prepare_bundle().write_manifest(bundle)
    (bundle / ".DS_Store").write_text("2")  # Finder는 폴더를 열기만 해도 이 파일을 고친다
    proc = install(tmp_path, bundle, str(tmp_path / "new"))
    assert proc.returncode == 0, proc.stderr


def test_reinstalling_does_not_keep_the_old_python(tmp_path):
    bundle, target = make_bundle(tmp_path / "bundle", "x"), tmp_path / "wav2txt"
    assert install(tmp_path, bundle).returncode == 0
    python = target / "venv" / "bin" / "python"
    python.unlink()
    python.symlink_to("/usr/bin/false")  # 번들의 파이썬 버전이 바뀌면, 남아 있던 링크가 옛 파이썬을 가리킨다
    proc = install(tmp_path, bundle)
    assert proc.returncode == 0, proc.stderr
    assert subprocess.run([str(python), "-c", ""]).returncode == 0


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git 저장소가 아니다")
def test_bundles_are_ignored_by_git():
    pb = load_prepare_bundle()
    for cuda, system, machine in ((None, "darwin", "arm64"), ("13.2", "linux", "x86_64")):
        name = pb.bundle_name({"os": system, "machine": machine, "python": "3.12", "cuda": cuda})
        assert subprocess.run(["git", "check-ignore", "-q", f"{name}/models/model.safetensors"], cwd=ROOT).returncode == 0, name
        assert subprocess.run(["git", "check-ignore", "-q", f"{name}/README.md"], cwd=ROOT).returncode == 0, name


def _ignored(path: str) -> bool:
    return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git 저장소가 아니다")
@pytest.mark.parametrize("path", [
    "terms.txt", "통화.wav", "통화.m4a", "녹음/회의.mp3", "a.aac", "a.flac", "a.aiff", "a.aif", "a.caf", "a.mp4", "a.ogg", "a.opus", "a.wma", "a.amr", "a.3gp", "A.MP3",
    "통화.txt", "results/0123456789ab.json", "samples/내부녹음/통화.wav", "samples/testsets/REPORT.md", ".env", ".claude/settings.local.json",
])
def test_recordings_transcripts_and_the_dictionary_stay_out_of_git(path):
    # 실제 통화 녹음과 그 대본, 사람 이름이 들어갈 수 있는 용어 사전은 저장소에 올라가면 안 된다
    assert _ignored(path), path


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git 저장소가 아니다")
@pytest.mark.parametrize("path", ["examples/terms-s2b.txt", "docs/images/screen.png", "docs/accuracy.md", "src/wav2txt/ui/help.html", ".env.example", ".claude/launch.json", "LICENSE"])
def test_files_the_repository_needs_are_not_ignored(path):
    assert not _ignored(path), path


def test_the_project_states_its_own_licence():
    # 이 저장소의 코드는 조건이 없는 MIT-0. 출처 표시 조건이 붙은 보통 MIT로 바뀌면 안 된다
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT No Attribution\n\nCopyright ")
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND' in text
    assert "shall be included in all copies" not in text and "subject to the following conditions" not in text
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "MIT-0" and project["license-files"] == ["LICENSE"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(LICENSE)" in readme and "MIT-0" in readme


def test_bundled_source_carries_the_licence(tmp_path):
    # wheel은 복사한 소스에서 만든다. LICENSE가 빠지면 pyproject의 license-files가 가리키는 파일이 없어 빌드가 멈춘다
    load_prepare_bundle().stage_source(tmp_path / "src-copy", None)
    assert (tmp_path / "src-copy" / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
