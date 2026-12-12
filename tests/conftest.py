import pytest


@pytest.fixture(autouse=True)
def _enable_passive_index_for_legacy_tests(monkeypatch):
    """Passive catalogue indexing is explicit opt-in in production. Legacy tests exercise the
    indexing code path, so opt in by default here; tests asserting the default delenv it."""
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "1")
