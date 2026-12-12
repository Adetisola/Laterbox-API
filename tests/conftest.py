import pytest


@pytest.fixture
def passive_index_enabled(monkeypatch):
    """Opt a test module into passive catalogue indexing (production default is OFF).

    Deliberately NOT autouse: all other tests run with the real production defaults so a
    wrong default cannot be masked. Use via `pytestmark = pytest.mark.usefixtures(...)`."""
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "1")
