"""[온라인 전용] 오프라인 번들을 만든다.

인터넷이 되는 컴퓨터(대상과 같은 OS·CPU·파이썬 버전)에서 실행한다:

    uv run --group bundle python scripts/prepare_bundle.py
    uv run --group bundle python scripts/prepare_bundle.py --models-from models  # 받아 둔 모델 재사용

번들 폴더 이름에 대상 플랫폼이 붙는다 (예: wav2txt-bundle-macos-arm64-py3.12, wav2txt-bundle-linux-x86_64-cu13-py3.12).
Linux CUDA 번들은 인터넷이 되는 Linux 컴퓨터에서 만든다.

하는 일:
  1. 모델 2개를 준비한다 (Hugging Face에서 models.lock.json의 버전을 받거나 --models-from 폴더에서 복사, 커밋 해시 기록)
  2. 라이선스를 점검하고 THIRD_PARTY_NOTICES.md를 만든다 (금지·판단불가가 있으면 여기서 중단)
  3. 설치에 필요한 모든 wheel을 모은다 (transformers는 uv.lock에 고정된 커밋으로 빌드)
  4. 설치 스크립트, 출처 표시 문서, 해시 목록을 넣는다

주의: 이 스크립트는 네트워크를 써야 하므로 `wav2txt` 패키지를 import하지 않는다
(패키지를 import하면 오프라인 설정이 강제로 켜진다).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 실행에 필요한 파일만 받는다 (평가용 이미지·테스트 음성·FP8 GPU 전용 스케일 제외)
MODELS = {
    "cohere-transcribe-2.0": {
        "repo_id": "CohereLabs/cohere-transcribe-2.0",
        "license": "Apache-2.0",
        "allow_patterns": [
            "README.md",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "alignment_tokenizer/*",
            "model.safetensors",
        ],
    },
    "speaker-diarization-community-1": {
        "repo_id": "pyannote/speaker-diarization-community-1",
        "license": "CC-BY-4.0",
        "allow_patterns": ["README.md", "config.yaml", "embedding/*", "plda/*", "segmentation/*"],
    },
}


# CUDA 메이저 버전별 최소 Linux NVIDIA 드라이버 (NVIDIA CUDA Compatibility 문서의 minor version compatibility 표:
# CUDA 12.x ≥ 525.60.13, CUDA 13.x ≥ 580). 13.x 값은 CUDA 13.0 출시 드라이버 버전이다.
MIN_LINUX_DRIVER = {"12": "525.60.13", "13": "580.65.06"}


def platform_info() -> dict:
    """번들 대상 플랫폼. 번들은 만든 컴퓨터와 같은 OS·CPU·Python·torch용이다."""
    import torch

    cuda = torch.version.cuda
    return {
        "os": sys.platform,
        "machine": platform.machine(),
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
        "torch": torch.__version__,
        "cuda": cuda,
        "min_driver": MIN_LINUX_DRIVER.get(cuda.split(".")[0]) if cuda else None,
    }


def bundle_name(info: dict) -> str:
    os_name = {"darwin": "macos"}.get(info["os"], info["os"])
    gpu = f"-cu{info['cuda'].split('.')[0]}" if info.get("cuda") else ""
    return f"wav2txt-bundle-{os_name}-{info['machine']}{gpu}-py{info['python']}"


def log(message: str) -> None:
    print(f"[prepare] {message}", flush=True)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, **kwargs)


# 개발·평가에 쓴 모델 버전(커밋 해시). 기본으로 이 버전을 받아, 어느 컴퓨터에서 받아도 같은 모델이 되게 한다.
MODELS_LOCK = ROOT / "models.lock.json"


def read_lock(path: Path = MODELS_LOCK) -> dict[str, str]:
    """models.lock.json → {모델 폴더 이름: 커밋 해시}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = set(MODELS) - set(data)
    if missing:
        sys.exit(f"{path}에 모델 버전이 없습니다: {', '.join(sorted(missing))}")
    return {name: data[name]["revision"] for name in MODELS}


# ---------------------------------------------------------------- 1. 모델
def download_models(models_dir: Path, token: str | None, pinned: dict[str, str] | None = None) -> dict:
    """모델을 받는다. pinned가 있으면 그 커밋을, 없으면 Hugging Face의 최신 커밋을 받는다."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError

    api = HfApi(token=token)
    revisions = {}
    for name, spec in MODELS.items():
        repo_id = spec["repo_id"]
        try:
            sha = pinned[name] if pinned else api.model_info(repo_id).sha
            log(f"{repo_id} @ {sha} 내려받는 중 → {models_dir / name}")
            snapshot_download(
                repo_id, revision=sha, local_dir=models_dir / name,
                allow_patterns=spec["allow_patterns"], token=token,
            )
        except GatedRepoError:
            sys.exit(
                f"\n'{repo_id}'는 접근 동의가 필요한 모델입니다.\n"
                f"  1) https://huggingface.co/{repo_id} 에서 조건에 동의하세요 (회사 관리 계정 권장)\n"
                "  2) 같은 계정의 토큰으로 `hf auth login` 하거나 HF_TOKEN 환경변수를 설정하세요\n"
            )
        revisions[name] = {"repo_id": repo_id, "revision": sha, "license": spec["license"]}
    (models_dir / "REVISIONS.json").write_text(
        json.dumps(revisions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return revisions


def copy_models(source: Path, models_dir: Path) -> dict:
    revisions = json.loads((source / "REVISIONS.json").read_text(encoding="utf-8"))
    missing = set(MODELS) - set(revisions)
    if missing:
        sys.exit(f"{source}/REVISIONS.json에 {sorted(missing)} 정보가 없습니다. --models-from 없이 다시 받으세요.")
    if models_dir.exists():
        if models_dir.samefile(source):  # 이 번들에 이미 있는 모델을 가리켰다. 지우고 복사하면 원본이 사라진다
            log(f"이 번들의 모델을 그대로 씁니다: {models_dir}")
            return revisions
        shutil.rmtree(models_dir)
    log(f"모델 복사: {source} → {models_dir}")
    shutil.copytree(source, models_dir, ignore=shutil.ignore_patterns(".cache", ".DS_Store"))
    return revisions


# ---------------------------------------------------------------- 3. wheel
def export_requirements(path: Path) -> None:
    run(
        [
            "uv", "export", "--frozen", "--no-dev", "--no-emit-project",
            "--no-hashes", "--format", "requirements-txt", "-o", str(path),
        ],
        cwd=ROOT,
    )


def source_commit(root: Path = ROOT) -> str | None:
    """지금 소스의 git 커밋. 커밋하지 않은 수정이나 새 소스 파일이 있으면 끝에 '-dirty'가 붙는다. git 저장소가 아니면 None."""
    try:
        proc = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=root, capture_output=True, text=True
        )
    except OSError:
        return None
    commit = proc.stdout.strip()
    if proc.returncode != 0 or not commit:
        return None
    # git describe는 git에 넣지 않은 새 파일을 모르지만, 번들에는 그 파일도 들어간다
    new = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "src"], cwd=root, capture_output=True, text=True
    )
    return f"{commit}-dirty" if new.stdout.strip() and not commit.endswith("-dirty") else commit


def stage_source(dest: Path, commit: str | None) -> None:
    """wheel을 만들 소스를 dest로 복사하고 커밋을 적어 넣는다 (`wav2txt --doctor`가 설치된 코드의 커밋을 보여 준다)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "README.md", "LICENSE"):  # LICENSE: pyproject의 license-files가 가리킨다
        shutil.copy(ROOT / name, dest / name)
    shutil.copytree(ROOT / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    if commit:
        (dest / "src" / "wav2txt" / "_commit").write_text(f"{commit}\n", encoding="utf-8")


def collect_wheels(wheels_dir: Path, requirements: Path, commit: str | None) -> None:
    """uv.lock 그대로의 버전으로 wheel을 모은다. 소스만 있는 패키지(transformers git 등)는 직접 빌드한다."""
    if wheels_dir.exists():  # 같은 폴더에 다시 만들 때 옛 wheel이 남으면 설치가 실패하거나, 라이선스를 점검하지 않은 패키지가 섞인다
        shutil.rmtree(wheels_dir)
    wheels_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="wav2txt-build-") as tmp:
        stage_source(Path(tmp), commit)
        run(["uv", "build", "--wheel", "--out-dir", str(wheels_dir)], cwd=tmp)
    run(
        [sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-r", str(requirements), "-w", str(wheels_dir)],
        cwd=ROOT,
    )


def pin_git_requirements(requirements: Path, wheels_dir: Path) -> None:
    """'transformers @ git+https://...' 줄을 빌드된 wheel 버전 'transformers==X'로 바꾼다.

    오프라인 설치(pip --no-index)는 git 주소에서 받을 수 없으므로, 번들 안의 wheel을 가리키게 한다.
    """
    lines = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*(git\+|https?://)", line)
        if match:
            name = match.group(1)
            wheel_prefix = re.sub(r"[-.]+", "_", name).lower() + "-"
            built = [w for w in wheels_dir.glob("*.whl") if w.name.lower().startswith(wheel_prefix)]
            if len(built) != 1:
                sys.exit(f"{name}의 wheel을 하나로 특정할 수 없습니다: {[w.name for w in built]}")
            version = built[0].name.split("-")[1]
            log(f"고정: {line.split(';')[0].strip()} → {name}=={version}")
            marker = line.split(";", 1)[1] if ";" in line else ""
            line = f"{name}=={version}" + (f" ;{marker}" if marker else "")
        lines.append(line)
    requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 4. 마무리
def write_manifest(bundle: Path) -> None:
    lines = []
    # .DS_Store는 Finder가 폴더를 열기만 해도 고쳐서, 넣으면 멀쩡한 번들이 손상된 것으로 나온다
    skip = {"MANIFEST.sha256", ".DS_Store"}
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name not in skip):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        lines.append(f"{digest.hexdigest()}  {path.relative_to(bundle).as_posix()}")
    (bundle / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="오프라인 번들 만들기 (인터넷 필요)")
    parser.add_argument("--output", type=Path, help="번들 폴더 (기본: ./wav2txt-bundle-<플랫폼>)")
    parser.add_argument("--models-from", type=Path, help="이미 받아 둔 models 폴더 (REVISIONS.json 포함)를 복사해 쓴다")
    parser.add_argument(
        "--models-only", action="store_true",
        help="모델만 <output>/models 에 내려받는다 (개발용: --output . 이면 ./models)",
    )
    parser.add_argument(
        "--latest", action="store_true",
        help="models.lock.json에 고정한 버전 대신 Hugging Face의 최신 버전을 받는다 (모델을 올릴 때만, 받은 뒤 평가하고 lock을 고친다)",
    )
    args = parser.parse_args()

    info = platform_info()
    if info["cuda"] and info["min_driver"] is None:
        log(f"주의: CUDA {info['cuda']}의 최소 드라이버 버전을 모릅니다. MIN_LINUX_DRIVER에 추가하세요 (설치 때 드라이버 점검을 건너뜀)")
    bundle = (args.output or ROOT / bundle_name(info)).resolve()
    bundle.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    # 1. 모델
    if args.models_from:
        revisions = copy_models(args.models_from.resolve(), bundle / "models")
    else:
        revisions = download_models(bundle / "models", token, None if args.latest else read_lock())
    if args.models_only:
        log(f"모델 준비 완료: {bundle / 'models'}")
        return

    if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode != 0:
        sys.exit("pip이 필요합니다: `uv run --group bundle python scripts/prepare_bundle.py ...`로 실행하세요.")

    # 2. 라이선스 점검 (현재 가상환경 = uv.lock과 같은 버전의 패키지를 검사)
    requirements = bundle / "requirements.lock.txt"
    export_requirements(requirements)
    licenses_dir = bundle / "licenses"
    licenses_dir.mkdir(exist_ok=True)
    run(
        [
            sys.executable, str(ROOT / "scripts" / "check_licenses.py"),
            "--requirements", str(requirements),
            "--models", str(bundle / "models" / "REVISIONS.json"),
            "--output", str(licenses_dir / "THIRD_PARTY_NOTICES.md"),
        ]
    )
    shutil.copy(ROOT / "licenses" / "NOTICE.md", licenses_dir / "NOTICE.md")
    shutil.copy(ROOT / "licenses" / "allowlist.toml", licenses_dir / "allowlist.toml")
    for name in revisions:
        shutil.copy(bundle / "models" / name / "README.md", licenses_dir / f"MODEL_CARD_{name}.md")

    # 3. wheel
    commit = source_commit()
    if commit is None or commit.endswith("-dirty"):
        log(f"주의: 커밋하지 않은 수정이 있거나 git 저장소가 아닙니다 (기록할 커밋: {commit or '없음'})")
    collect_wheels(bundle / "wheels", requirements, commit)
    pin_git_requirements(requirements, bundle / "wheels")

    # 4. 설치 스크립트·문서·해시
    install = bundle / "install_offline.sh"
    shutil.copy(ROOT / "scripts" / "install_offline.sh", install)
    install.chmod(0o755)
    shutil.copy(ROOT / "README.md", bundle / "README.md")
    shutil.copytree(ROOT / "examples", bundle / "examples", dirs_exist_ok=True)  # 업무 용어 교정 사전 예시
    (bundle / "PYTHON_VERSION").write_text(f"{info['python']}\n", encoding="utf-8")
    (bundle / "PLATFORM.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (bundle / "BUNDLE_INFO.txt").write_text(
        f"생성일: {date.today().isoformat()}\n"
        f"wav2txt 커밋: {commit or '기록 없음'}\n"
        f"플랫폼: {sys.platform} / {os.uname().machine}\n"
        f"Python: {sys.version.split()[0]}\n"
        f"torch: {info['torch']} (CUDA {info['cuda'] or '없음'})\n"
        + "".join(f"모델: {r['repo_id']} @ {r['revision']} ({r['license']})\n" for r in revisions.values()),
        encoding="utf-8",
    )
    for cache in (bundle / "models").glob("*/.cache"):
        shutil.rmtree(cache)
    write_manifest(bundle)
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()) / 1e9
    log(f"번들 완료: {bundle} ({size:.1f} GB)")


if __name__ == "__main__":
    main()
