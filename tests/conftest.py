import pytest

from startupiq.schemas import StartupInput
from tests import fixtures as F


@pytest.fixture
def startup() -> StartupInput:
    return StartupInput(**F.RAW)


@pytest.fixture
def fin():
    return F.fin_report()


@pytest.fixture
def no_sleep(monkeypatch):
    """Record backoff sleeps instead of waiting."""
    calls = []
    monkeypatch.setattr("startupiq.llm.time.sleep", lambda s: calls.append(s))
    return calls
