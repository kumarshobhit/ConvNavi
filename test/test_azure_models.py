import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm import call_azure_models, llm_selector


@pytest.fixture(autouse=True)
def reset_token_counters(monkeypatch):
    for name in ("TOTAL_TOKENS", "TOTAL_TOKENS_IN", "TOTAL_TOKENS_OUT",
                 "TOTAL_COSTS", "QUERY_COSTS"):
        monkeypatch.setattr(llm_selector, name, 0)


@pytest.mark.parametrize("endpoint_suffix", ["", "/", "/openai/v1/"])
@pytest.mark.parametrize("max_tokens", [200, 350, 4096])
def test_deepseek_route_preserves_request_and_token_counts(monkeypatch, endpoint_suffix, max_tokens):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com" + endpoint_suffix)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    factory = MagicMock()
    client = factory.return_value.__enter__.return_value
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"category":"Cafe"}'),
                                 finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=31, completion_tokens=9),
    )
    monkeypatch.setattr(call_azure_models, "OpenAI", factory)

    assert llm_selector.pass_llm("Find a cafe", model="DeepSeek-V4-Pro", max_tokens=max_tokens,
                                temperature=0, system_prompt="Return JSON") == ('{"category":"Cafe"}', 31, 9)
    factory.assert_called_once_with(
        base_url="https://example.services.ai.azure.com/openai/v1/", api_key="test-key",
    )
    client.chat.completions.create.assert_called_once_with(
        model="DeepSeek-V4-Pro",
        messages=[{"role": "system", "content": "Return JSON"},
                  {"role": "user", "content": "Find a cafe"}],
        max_tokens=max_tokens, temperature=0,
    )
    assert llm_selector.get_total_tokens() == 40
    assert llm_selector.TOTAL_TOKENS_IN == 31
    assert llm_selector.TOTAL_TOKENS_OUT == 9


def test_deepseek_route_uses_environment_model_and_optional_system_prompt(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "DeepSeek-V4-Pro")
    provider = MagicMock(return_value=("ok", 2, 1))
    monkeypatch.setattr(call_azure_models, "call_azure_models", provider)

    assert llm_selector.pass_llm("query", max_tokens=350, temperature=0.2,
                                system_prompt=None) == ("ok", 2, 1)
    provider.assert_called_once_with(prompt="query", max_tokens=350, temperature=0.2,
                                     system_prompt=None, model="DeepSeek-V4-Pro")


@pytest.mark.parametrize("content,finish_reason,usage,error", [
    ("", "stop", True, "no visible response"),
    (None, "stop", True, "no visible response"),
    ("partial", "length", True, "response budget"),
    ("ok", "stop", False, "no token usage"),
])
def test_deepseek_route_rejects_unusable_responses(monkeypatch, content, finish_reason, usage, error):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    factory = MagicMock()
    factory.return_value.__enter__.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1) if usage else None,
    )
    monkeypatch.setattr(call_azure_models, "OpenAI", factory)

    with pytest.raises(RuntimeError, match=error):
        llm_selector.pass_llm("query", model="DeepSeek-V4-Pro")
    assert llm_selector.get_total_tokens() == 0


def test_gpt4o_route_is_unchanged(monkeypatch):
    provider = MagicMock(return_value=("gpt response", 3, 2))
    monkeypatch.setitem(sys.modules, "llm.call_openai", SimpleNamespace(call_openai=provider))
    azure_provider = MagicMock(side_effect=AssertionError("GPT must not use the DeepSeek route"))
    monkeypatch.setattr(call_azure_models, "call_azure_models", azure_provider)

    assert llm_selector.pass_llm("query", model="gpt-4o") == ("gpt response", 3, 2)
    provider.assert_called_once_with(prompt="query", max_tokens=200,
                                     system_prompt="You are an in car conversational assistant.",
                                     temperature=0, model="gpt-4o")
    azure_provider.assert_not_called()