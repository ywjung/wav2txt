import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_licenses.py"
spec = importlib.util.spec_from_file_location("check_licenses", SCRIPT)
cl = importlib.util.module_from_spec(spec)
sys.modules["check_licenses"] = cl
spec.loader.exec_module(cl)


@pytest.mark.parametrize(
    "text, category",
    [
        ("MIT", cl.ALLOWED),
        ("BSD-3-Clause", cl.ALLOWED),
        ("Apache-2.0", cl.ALLOWED),
        ("Apache Software License", cl.ALLOWED),
        ("Python Software Foundation License", cl.ALLOWED),
        ("MPL-2.0", cl.ALLOWED),
        ("LGPL-2.1-or-later", cl.CAUTION),
        ("GNU Lesser General Public License v3 (LGPLv3)", cl.CAUTION),
        ("GPL-3.0-only", cl.DENIED),
        ("GNU General Public License v2 (GPLv2)", cl.DENIED),
        ("AGPL-3.0", cl.DENIED),
        ("CC-BY-NC-4.0", cl.DENIED),
        ("SSPL-1.0", cl.DENIED),
        ("Proprietary, all rights reserved", cl.UNKNOWN),
        ("", cl.UNKNOWN),
    ],
)
def test_classify_text(text, category):
    assert cl.classify_text(text)[0] == category


def test_spdx_or_takes_most_permissive_and_and_takes_strictest():
    assert cl.classify_text("MIT OR GPL-2.0")[0] == cl.ALLOWED
    assert cl.classify_text("MIT AND LGPL-2.1")[0] == cl.CAUTION
    assert cl.classify_text("BSD-3-Clause AND GPL-3.0")[0] == cl.DENIED


def test_permissive_boilerplate_does_not_trigger_gpl():
    psf = (
        "Historically, most, but not all, Python\nreleases have also been GPL-compatible; the table ...\n"
        'Stallman\'s lawyer has told CNRI\'s lawyer that 1.6.1 is "not incompatible" with the GPL.\n'
        "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2"
    )
    assert cl.classify_text(psf)[0] == cl.ALLOWED
    llvm = (
        "Apache License\nIn addition, if you combine or link compiled forms of this Software with software that is\n"
        "licensed under the GPLv2 (\"Combined Software\") ... but only in their entirety and only with respect to\n"
        "the Combined Software."
    )
    assert cl.classify_text(llvm)[0] == cl.ALLOWED


def test_real_gpl_next_to_boilerplate_is_still_caught():
    text = (
        "Historically, most, but not all, Python releases have also been GPL-compatible; "
        '... "not incompatible" with the GPL.\n'
        "Bundled component: License: GPL-2.0-only"
    )
    assert cl.classify_text(text)[0] == cl.DENIED


def test_reviewed_version_mismatch_requires_new_review():
    entry = cl.check_package("pytest", {"pytest": {"reviewed_version": "0.0.1", "reason": "x"}})
    assert entry.category == cl.UNKNOWN and "다시 검토" in entry.note


def test_read_requirements_skips_other_platforms(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text(
        "numpy==2.0\n"
        "nvidia-cublas==1.0 ; sys_platform == 'linux-never'\n"
        "transformers @ git+https://github.com/huggingface/transformers@abc\n"
        "    # via wav2txt\n"
    )
    assert cl.read_requirements(req) == ["numpy", "transformers"]


@pytest.mark.parametrize(
    "expression, category",
    [
        ("GPL-3.0-only AND (MIT OR Apache-2.0)", cl.DENIED),  # 괄호 안의 OR가 바깥의 GPL까지 고르는 것은 아니다
        ("(MIT OR Apache-2.0) AND GPL-3.0-only", cl.DENIED),
        ("MIT AND (Apache-2.0 OR GPL-2.0)", cl.ALLOWED),
        ("(MIT AND GPL-3.0) OR Apache-2.0", cl.ALLOWED),
        ("MIT OR BSD-3-Clause AND GPL-3.0", cl.ALLOWED),  # AND가 OR보다 먼저 묶인다
        ("(MIT OR GPL-3.0)", cl.ALLOWED),
        ("MIT AND LicenseRef-Vendor", cl.UNKNOWN),
        ("Apache-2.0 AND BSL-1.0 AND CNRI-Python", cl.ALLOWED),
        ("BUSL-1.1", cl.DENIED),
    ],
)
def test_nested_spdx_expressions(expression, category):
    assert cl.classify_text(expression)[0] == category


@pytest.mark.parametrize(
    "declared",
    ["License-Expression: MIT AND LicenseRef-Vendor", "License: Vendor EULA", "Classifier: License :: Other/Proprietary License"],
)
def test_unrecognised_declared_license_is_not_hidden_by_a_bundled_file(declared, tmp_path, monkeypatch):
    info = tmp_path / "vendorlib-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: vendorlib\nVersion: 1.0\n{declared}\n")
    (info / "LICENSE").write_text("Permission is hereby granted, free of charge, to any person")  # 안에 든 다른 라이브러리의 MIT
    (info / "RECORD").write_text("vendorlib-1.0.dist-info/METADATA,,\nvendorlib-1.0.dist-info/LICENSE,,\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert cl.check_package("vendorlib", {}).category == cl.UNKNOWN
    assert cl.check_package("vendorlib", {"vendorlib": {"reason": "검토함"}}).category == cl.REVIEWED


def test_requirement_that_cannot_be_read_fails_the_check(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text("numpy==2.0\n./vendor/some-lib\n")
    names = cl.read_requirements(req)
    assert names == ["numpy", "./vendor/some-lib"]
    assert cl.check_package(names[1], {}).category == cl.UNKNOWN
