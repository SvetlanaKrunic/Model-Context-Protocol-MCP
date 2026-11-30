from pathlib import Path

import pytest

from research_assistant.config import DEFAULT_MODEL, ConfigError, load_settings


def test_loads_required_key_with_defaults() -> None:
    settings = load_settings({"ANTHROPIC_API_KEY": "test-key"})

    assert settings.anthropic_api_key == "test-key"
    assert settings.model == DEFAULT_MODEL
    assert settings.log_level == "INFO"


def test_overrides_model_and_normalizes_log_level() -> None:
    settings = load_settings(
        {"ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_MODEL": "custom-model", "LOG_LEVEL": "debug"}
    )

    assert settings.model == "custom-model"
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("value", ["", "   "])
def test_missing_api_key_raises(value: str) -> None:
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load_settings({"ANTHROPIC_API_KEY": value})


def test_api_key_is_optional_when_not_required() -> None:
    settings = load_settings({}, require_api_key=False)

    assert settings.anthropic_api_key is None


def test_invalid_log_level_raises() -> None:
    with pytest.raises(ConfigError, match="LOG_LEVEL"):
        load_settings({"ANTHROPIC_API_KEY": "test-key", "LOG_LEVEL": "LOUD"})


def test_paper_dir_defaults_and_overrides() -> None:
    assert load_settings({"ANTHROPIC_API_KEY": "k"}).paper_dir == Path("papers")
    custom = load_settings({"ANTHROPIC_API_KEY": "k", "PAPER_DIR": " data/papers "})
    assert custom.paper_dir == Path("data/papers")


def test_repr_does_not_leak_api_key() -> None:
    settings = load_settings({"ANTHROPIC_API_KEY": "secret-value"})

    assert "secret-value" not in repr(settings)


def test_http_settings_default_to_local_stdio() -> None:
    settings = load_settings({}, require_api_key=False)

    assert (settings.mcp_transport, settings.host, settings.port) == ("stdio", "127.0.0.1", 8000)
    assert settings.mcp_auth_token is None


def test_local_http_server_needs_no_token() -> None:
    settings = load_settings({"MCP_TRANSPORT": "HTTP", "PORT": "9000"}, require_api_key=False)

    assert (settings.mcp_transport, settings.port) == ("http", 9000)


def test_public_http_server_requires_a_token() -> None:
    env = {"MCP_TRANSPORT": "http", "HOST": "0.0.0.0"}
    with pytest.raises(ConfigError, match="MCP_AUTH_TOKEN"):
        load_settings(env, require_api_key=False)

    settings = load_settings({**env, "MCP_AUTH_TOKEN": "secret"}, require_api_key=False)
    assert settings.mcp_auth_token == "secret"
    assert "secret" not in repr(settings)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"MCP_TRANSPORT": "sse"}, "MCP_TRANSPORT"),
        ({"PORT": "abc"}, "PORT"),
        ({"PORT": "70000"}, "PORT"),
    ],
)
def test_invalid_server_settings_raise(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(env, require_api_key=False)
