"""Shared test configuration for CrewAI's core package."""

from collections.abc import Generator
from importlib.util import find_spec

import pytest
from crewai.rag.config.utils import clear_rag_config


@pytest.fixture(autouse=True)
def reset_global_rag_client() -> Generator[None, None, None]:
    """Drop the cached global RAG client before and after every test.

    It lives in a context variable; without a reset, a client built by one test
    (real storage, real embedder) would bypass the patches of the next test that
    runs in the same worker.
    """
    clear_rag_config()
    yield
    clear_rag_config()


@pytest.fixture
def temporary_account(monkeypatch: pytest.MonkeyPatch) -> None:
    """This machine holds a temporary AMP account for whichever AMP the test
    points at, so a run with no login uploads its trace there
    (`crewai_core.auth.placeholder`)."""
    from datetime import datetime, timedelta, timezone

    from crewai_core.auth.placeholder import Placeholder, origin_of

    def saved(base_url: str) -> Placeholder:
        return Placeholder(
            token="pat_test",
            organization_uuid="0f3c2a5e-7d4b-4c1e-9a8f-1b2c3d4e5f60",
            expires_at=datetime.now(timezone.utc) + timedelta(days=7),
            claim_url="https://amp.test/claim?code=test",
            origin=origin_of(base_url),
        )

    monkeypatch.setattr(
        "crewai.telemetry.tracing.ephemeral.saved_placeholder", saved
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip ``requires_chromadb`` tests when chromadb is not installed."""
    if find_spec("chromadb") is not None:
        return
    skip = pytest.mark.skip(reason="chromadb is not installed (crewai[chromadb])")
    for item in items:
        if "requires_chromadb" in item.keywords:
            item.add_marker(skip)
