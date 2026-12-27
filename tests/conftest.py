import pytest


@pytest.fixture(autouse=True)
def no_personal_terms(monkeypatch):
    """개발자의 ./terms.txt·환경 변수가 테스트 결과를 바꾸지 않게, 기본 사전의 파일 이름을 바꿔 둔다."""
    monkeypatch.delenv("WAV2TXT_TERMS", raising=False)
    monkeypatch.setattr("wav2txt.terms.TERMS_FILE", "terms-for-tests.txt")


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    """개발자의 컴퓨터에 켜 둔 Ollama와 환경 변수를 쓰지 않게 한다 (1번 포트에는 아무것도 없다)."""
    monkeypatch.delenv("WAV2TXT_SUMMARY_MODEL", raising=False)
    monkeypatch.setenv("WAV2TXT_OLLAMA_URL", "http://127.0.0.1:1")


@pytest.fixture(autouse=True)
def no_kept_results(monkeypatch):
    """테스트가 돌린 서버가 개발자의 결과 폴더에 쓰거나 거기 있는 것을 지우지 않게 한다."""
    monkeypatch.setenv("WAV2TXT_RESULTS", "none")


@pytest.fixture
def ollama():
    from fake_ollama import FakeOllama

    fake = FakeOllama()
    yield fake
    fake.close()
