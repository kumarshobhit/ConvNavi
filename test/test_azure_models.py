from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm import call_azure_models, llm_selector


@pytest.mark.parametrize("model", ["DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "DeepSeek-V3.2", "Kimi-K2", "Kimi-K2.5"])
@pytest.mark.parametrize("endpoint_suffix", ["", "/", "/openai/v1/"])
def test_direct_azure_routing_preserves_request_and_diagnostics(monkeypatch, model, endpoint_suffix):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com" + endpoint_suffix)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    factory = MagicMock()
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"category":"Cafes"}'), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=31, completion_tokens=9), model=model + "-version", id="response-id",
    )
    client = factory.return_value.__enter__.return_value
    client.chat.completions.create.return_value = response
    monkeypatch.setattr(call_azure_models, "OpenAI", factory)
    llm_selector.begin_llm_diagnostics(True)
    try:
        assert llm_selector.pass_llm("Find a cafe", model=model, max_tokens=200, temperature=0,
                                     system_prompt="Return JSON") == ('{"category":"Cafes"}', 31, 9)
        factory.assert_called_once_with(base_url="https://example.services.ai.azure.com/openai/v1/", api_key="test-key")
        expected = dict(model=model, messages=[{"role": "system", "content": "Return JSON"},
                                               {"role": "user", "content": "Find a cafe"}],
                        max_tokens=200, temperature=0)
        if model not in ("Kimi-K2", "DeepSeek-V4-Pro"):
            expected["extra_body"] = {"thinking": {"type": "disabled"}}
        client.chat.completions.create.assert_called_once_with(**expected)
        assert llm_selector.get_llm_diagnostics()[0]["response_model"] == model + "-version"
    finally:
        llm_selector.begin_llm_diagnostics(False)


@pytest.mark.parametrize("content,finish_reason,usage,error", [
    ("", "stop", True, "no visible response"),
    ("partial", "length", True, "response budget"),
    ("ok", "stop", False, "no token usage"),
])
def test_direct_azure_rejects_unusable_responses(monkeypatch, content, finish_reason, usage, error):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    factory = MagicMock()
    factory.return_value.__enter__.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1) if usage else None,
    )
    monkeypatch.setattr(call_azure_models, "OpenAI", factory)
    with pytest.raises(RuntimeError, match=error):
        call_azure_models.call_azure_models("query", 200, 0, None, "Kimi-K2")