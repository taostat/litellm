import os
from unittest.mock import patch

import pytest

import litellm

GM_API_BASE = "https://api.saygm.com/v1"

GM_MODELS = [
    "gm/openai/gpt-5.6-sol",
    "gm/openai/gpt-5.6-luna",
    "gm/openai/gpt-5.6-terra",
    "gm/openai/gpt-5.5",
    "gm/openai/gpt-5.5-pro",
    "gm/openai/gpt-5.4",
    "gm/openai/gpt-5.4-mini",
    "gm/openai/gpt-5.4-nano",
    "gm/openai/o3",
    "gm/openai/o4-mini",
    "gm/anthropic/claude-opus-5",
    "gm/anthropic/claude-sonnet-5",
    "gm/anthropic/claude-fable-5",
    "gm/anthropic/claude-opus-4-8",
    "gm/anthropic/claude-opus-4-7",
    "gm/anthropic/claude-sonnet-4-6",
    "gm/anthropic/claude-haiku-4-5",
]


def test_gm_json_registry():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert JSONProviderRegistry.exists("gm")
    config = JSONProviderRegistry.get("gm")
    assert config is not None
    assert config.base_url == GM_API_BASE
    assert config.api_key_env == "GM_API_KEY"
    assert config.api_base_env == "GM_API_BASE"
    assert "/v1/chat/completions" in config.supported_endpoints
    assert "/v1/responses" in config.supported_endpoints


def test_gm_dynamic_config_env_vars():
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = create_config_class(JSONProviderRegistry.get("gm"))()

    with patch.dict(
        os.environ,
        {
            "GM_API_KEY": "test-key",
            "GM_API_BASE": "https://custom.saygm.example/v1",
        },
    ):
        api_base, api_key = config._get_openai_compatible_provider_info(None, None)

    assert api_base == "https://custom.saygm.example/v1"
    assert api_key == "test-key"


def test_gm_provider_detection_by_prefix():
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, _, api_base = get_llm_provider("gm/openai/gpt-5.5")

    assert model == "openai/gpt-5.5"
    assert provider == "gm"
    assert api_base == GM_API_BASE


def test_gm_api_base_override():
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, api_key, api_base = get_llm_provider(
        model="gm/anthropic/claude-opus-5",
        custom_llm_provider=None,
        api_base="https://custom.example.com/v1",
        api_key="sk-test",
    )

    assert provider == "gm"
    assert api_base == "https://custom.example.com/v1"
    assert api_key == "sk-test"


def test_gm_chat_complete_url():
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = create_config_class(JSONProviderRegistry.get("gm"))()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gpt-5.5",
            optional_params={},
            litellm_params={},
        )
        == f"{GM_API_BASE}/chat/completions"
    )


def test_gm_responses_api_config():
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.utils import ProviderConfigManager

    config = ProviderConfigManager.get_provider_responses_api_config(
        provider="gm",
        model="openai/gpt-5.5",
    )

    assert isinstance(config, OpenAIResponsesAPIConfig)
    assert config.custom_llm_provider == "gm"
    assert (
        config.get_complete_url(api_base=None, litellm_params={})
        == f"{GM_API_BASE}/responses"
    )


class TestGmCostMap:
    """The gm models are registered in the cost map so LiteLLM can price requests."""

    @pytest.fixture(autouse=True)
    def _use_local_model_cost_map(self, monkeypatch):
        original_model_cost = litellm.model_cost
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        litellm.model_cost = litellm.get_model_cost_map(url="")
        litellm.get_model_info.cache_clear()
        try:
            yield
        finally:
            litellm.model_cost = original_model_cost
            litellm.get_model_info.cache_clear()

    def test_models_registered_with_capabilities(self):
        for model in GM_MODELS:
            info = litellm.get_model_info(model)
            assert info["litellm_provider"] == "gm"
            assert info["mode"] == "chat"
            assert litellm.supports_function_calling(model) is True, model
            assert info["input_cost_per_token"] > 0, model
            assert info["output_cost_per_token"] > 0, model

    def test_context_and_output_limits(self):
        assert (
            litellm.get_model_info("gm/openai/gpt-5.6-sol")["max_input_tokens"]
            == 1050000
        )
        assert (
            litellm.get_model_info("gm/openai/gpt-5.6-sol")["max_output_tokens"]
            == 128000
        )
        assert (
            litellm.get_model_info("gm/openai/gpt-5.5")["max_input_tokens"] == 1000000
        )
        assert (
            litellm.get_model_info("gm/anthropic/claude-sonnet-4-6")["max_output_tokens"]
            == 64000
        )
        assert (
            litellm.get_model_info("gm/anthropic/claude-haiku-4-5")["max_output_tokens"]
            == 32000
        )

    def test_cost_is_wired(self):
        prompt_cost, completion_cost = litellm.cost_per_token(
            model="gm/openai/gpt-5.5",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
        assert prompt_cost == pytest.approx(5.00)
        assert completion_cost == pytest.approx(30.00)

        prompt_cost, completion_cost = litellm.cost_per_token(
            model="gm/openai/gpt-5.6-luna",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
        assert prompt_cost == pytest.approx(0.20)
        assert completion_cost == pytest.approx(1.20)

    def test_cache_read_cost_is_wired(self):
        assert (
            litellm.model_cost["gm/openai/gpt-5.5"]["cache_read_input_token_cost"]
            == 5e-07
        )
