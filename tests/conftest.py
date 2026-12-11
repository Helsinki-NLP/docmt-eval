import pytest


@pytest.fixture(autouse=True)
def _isolated_comet_cache(tmp_path, monkeypatch):
    """Never touch the user's real COMET cache or packs: every test gets its own."""
    monkeypatch.setenv("DOCMT_EVAL_CACHE", str(tmp_path / "comet-cache.sqlite"))
    monkeypatch.setenv("DOCMT_EVAL_PACKS", str(tmp_path / "packs"))
