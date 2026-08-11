import os
from unittest.mock import patch

import litellm

SAYGM_API_BASE = "https://api.saygm.com/v1"


def test_saygm_json_registry():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert JSONProviderRegistry.exists("saygm")
    config = JSONProviderRegistry.get("saygm")
    assert config is not None
    assert config.base_url == SAYGM_API_BASE
    assert config.api_key_env == "SAYGM_API_KEY"
    assert config.api_base_env == "SAYGM_API_BASE"
    assert config.anthropic_messages_api_key_header == "x-api-key"
    assert "/v1/chat/completions" in config.supported_endpoints
    assert "/v1/responses" in config.supported_endpoints
    assert "/v1/messages" in config.supported_endpoints


def test_saygm_dynamic_config_env_vars():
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


def test_saygm_provider_detection_by_prefix():
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, _, api_base = get_llm_provider("saygm/gpt-5.5")

    assert model == "gpt-5.5"
    assert provider == "saygm"
    assert api_base == SAYGM_API_BASE


def test_saygm_api_base_override():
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


def test_saygm_chat_complete_url():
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


def test_saygm_responses_api_config():
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.utils import ProviderConfigManager

    config = ProviderConfigManager.get_provider_responses_api_config(
        provider="saygm",
        model="gpt-5.5",
    )
    assert isinstance(config, OpenAIResponsesAPIConfig)
    assert config.custom_llm_provider == "saygm"
    assert config.get_complete_url(api_base=None, litellm_params={}) == f"{SAYGM_API_BASE}/responses"


def test_saygm_anthropic_messages_config():
    from litellm.llms.openai_like.messages.transformation import (
        JSONProviderAnthropicMessagesConfig,
    )

    config = litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
        provider=litellm.LlmProviders.SAYGM,
        model="claude-opus-5",
    )

    assert isinstance(config, JSONProviderAnthropicMessagesConfig)

    with patch.dict(os.environ, {"SAYGM_API_KEY": "test-key"}):
        headers, api_base = config.validate_anthropic_messages_environment(
            headers={},
            model="claude-opus-5",
            messages=[],
            optional_params={},
            litellm_params={},
        )

    assert headers["x-api-key"] == "test-key"
    assert "authorization" not in {key.lower() for key in headers}
    assert api_base is None


def test_saygm_anthropic_messages_preserves_caller_auth():
    config = litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
        provider=litellm.LlmProviders.SAYGM,
        model="claude-opus-5",
    )
    caller_headers = {"Authorization": "Bearer caller-token"}

    headers, _ = config.validate_anthropic_messages_environment(
        headers=caller_headers,
        model="claude-opus-5",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="generated-key",
    )

    assert headers["Authorization"] == "Bearer caller-token"
    assert "x-api-key" not in {key.lower() for key in headers}
