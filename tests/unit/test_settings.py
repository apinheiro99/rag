import pytest

from app.settings import SettingsService


@pytest.fixture
def store(monkeypatch):
    saved = {}

    async def get_setting(key, default=None):
        return saved.get(key, default)

    async def set_setting(key, value):
        saved[key] = value

    monkeypatch.setattr("app.settings.db.get_setting", get_setting)
    monkeypatch.setattr("app.settings.db.set_setting", set_setting)
    return saved


@pytest.mark.asyncio
async def test_rank_backend_and_model_survive_restart_without_touching_other_models(store):
    first = SettingsService()
    await first.update({"embedding_model": "embed", "llm_model": "llm"})
    await first.update({
        "reranker_model": "qwen3-reranker-8b",
        "overrides": {"rerank": {"backend": "llama.cpp", "url": "http://rank.test:8080/"}},
    })

    restarted = SettingsService()
    rerank = (await restarted.effective())["rerank"]

    assert (rerank["backend"], rerank["url"]) == ("llama.cpp", "http://rank.test:8080")
    assert await restarted.get("reranker_model") == "qwen3-reranker-8b"
    assert await restarted.get("embedding_model") == "embed"
    assert await restarted.get("llm_model") == "llm"


@pytest.mark.asyncio
async def test_default_backend_stays_lmstudio(store):
    assert (await SettingsService().effective())["rerank"]["backend"] == "lmstudio"


@pytest.mark.asyncio
@pytest.mark.parametrize("patch", [
    {"backend": "other"},
    {"backend": "llama.cpp"},
    {"backend": "llama.cpp", "url": "file:///etc/passwd"},
])
async def test_invalid_rank_backend_settings_are_rejected_and_not_saved(store, patch):
    service = SettingsService()
    with pytest.raises(ValueError):
        await service.update({"overrides": {"rerank": patch}})
    assert (await service.effective())["rerank"]["backend"] == "lmstudio"
