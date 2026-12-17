"""번들 이름·플랫폼 기록과 설치 스크립트의 사전 점검 (--check). uname·nvidia-smi는 가짜 명령으로 흉내 낸다."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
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


# ---------------------------------------------------------------- wav2txt --doctor


def doctor_lines(**kwargs):
    from wav2txt.cli import doctor

    lines = []
    code = doctor(argparse.Namespace(**{"device": "cpu", "terms": None, **kwargs}), out=lines.append)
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
