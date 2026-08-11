import os
from unittest.mock import patch

import pytest

import litellm

SAYGM_API_BASE = "https://api.saygm.com/v1"

GM_MODELS = [
    "saygm/gpt-5.6-sol",
    "saygm/gpt-5.6-luna",
    "saygm/gpt-5.6-terra",
    "saygm/gpt-5.5",
    "saygm/gpt-5.5-pro",
    "saygm/gpt-5.4",
    "saygm/gpt-5.4-mini",
    "saygm/gpt-5.4-nano",
    "saygm/o3",
    "saygm/o4-mini",
    "saygm/claude-opus-5",
    "saygm/claude-sonnet-5",
    "saygm/claude-fable-5",
    "saygm/claude-opus-4-8",
    "saygm/claude-opus-4-7",
    "saygm/claude-sonnet-4-6",
    "saygm/claude-haiku-4-5",
]


def test_gm_json_registry():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert JSONProviderRegistry.exists("saygm")
    config = JSONProviderRegistry.get("saygm")
    assert config is not None
    assert config.base_url == SAYGM_API_BASE
    assert config.api_key_env == "SAYGM_API_KEY"
    assert config.api_base_env == "SAYGM_API_BASE"
    assert "/v1/chat/completions" in config.supported_endpoints
    assert "/v1/responses" in config.supported_endpoints


def test_gm_dynamic_config_env_vars():
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = create_config_class(JSONProviderRegistry.get("saygm"))()

    with patch.dict(
        os.environ,
        {
            "SAYGM_API_KEY": "test-key",
            "SAYGM_API_BASE": "https://custom.saygm.example/v1",
        },
    ):
        api_base, api_key = config._get_openai_compatible_provider_info(None, None)

    assert api_base == "https://custom.saygm.example/v1"
    assert api_key == "test-key"


def test_gm_provider_detection_by_prefix():
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, _, api_base = get_llm_provider("saygm/gpt-5.5")

    assert model == "gpt-5.5"
    assert provider == "saygm"
    assert api_base == SAYGM_API_BASE


def test_gm_api_base_override():
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, api_key, api_base = get_llm_provider(
        model="saygm/claude-opus-5",
        custom_llm_provider=None,
        api_base="https://custom.example.com/v1",
        api_key="sk-test",
    )

    assert provider == "saygm"
    assert api_base == "https://custom.example.com/v1"
    assert api_key == "sk-test"


def test_gm_chat_complete_url():
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = create_config_class(JSONProviderRegistry.get("saygm"))()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gpt-5.5",
            optional_params={},
            litellm_params={},
        )
        == f"{SAYGM_API_BASE}/chat/completions"
    )


def test_gm_responses_api_config():
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.utils import ProviderConfigManager

    config = ProviderConfigManager.get_provider_responses_api_config(
        provider="saygm",
        model="gpt-5.5",
    )

    assert isinstance(config, OpenAIResponsesAPIConfig)
    assert config.custom_llm_provider == "saygm"
    assert (
        config.get_complete_url(api_base=None, litellm_params={})
        == f"{SAYGM_API_BASE}/responses"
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
            assert info["litellm_provider"] == "saygm"
            assert info["mode"] == "chat"
            assert litellm.supports_function_calling(model) is True, model
            assert info["input_cost_per_token"] > 0, model
            assert info["output_cost_per_token"] > 0, model

    def test_context_and_output_limits(self):
        assert (
            litellm.get_model_info("saygm/gpt-5.6-sol")["max_input_tokens"]
            == 1050000
        )
        assert (
            litellm.get_model_info("saygm/gpt-5.6-sol")["max_output_tokens"]
            == 128000
        )
        assert (
            litellm.get_model_info("saygm/gpt-5.5")["max_input_tokens"] == 1000000
        )
        assert (
            litellm.get_model_info("saygm/claude-sonnet-4-6")["max_output_tokens"]
            == 64000
        )
        assert (
            litellm.get_model_info("saygm/claude-haiku-4-5")["max_output_tokens"]
            == 32000
        )

    def test_cost_is_wired(self):
        prompt_cost, completion_cost = litellm.cost_per_token(
            model="saygm/gpt-5.5",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
        assert prompt_cost == pytest.approx(5.00)
        assert completion_cost == pytest.approx(30.00)

        prompt_cost, completion_cost = litellm.cost_per_token(
            model="saygm/gpt-5.6-luna",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
        assert prompt_cost == pytest.approx(0.20)
        assert completion_cost == pytest.approx(1.20)

    def test_cache_read_cost_is_wired(self):
        assert (
            litellm.model_cost["saygm/gpt-5.5"]["cache_read_input_token_cost"]
            == 5e-07
        )
