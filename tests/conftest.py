import pytest


@pytest.fixture(autouse=True)
def no_personal_terms(monkeypatch):
    """개발자의 ./terms.txt·환경 변수가 테스트 결과를 바꾸지 않게, 기본 사전의 파일 이름을 바꿔 둔다."""
    monkeypatch.delenv("WAV2TXT_TERMS", raising=False)
    monkeypatch.setattr("wav2txt.terms.TERMS_FILE", "terms-for-tests.txt")
