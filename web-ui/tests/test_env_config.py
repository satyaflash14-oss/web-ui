"""Tests for environment configuration validation."""

import os
import pytest
from unittest.mock import patch

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.env_config import (
    ConfigValidator,
    ValidationResult,
    is_valid_url,
    is_valid_boolean,
    is_valid_log_level,
    is_positive_integer,
    validate_startup_config,
    validate_provider_at_runtime,
    get_api_key_var,
    get_endpoint_var,
    format_errors,
    NO_API_KEY_PROVIDERS,
    PROVIDER_API_KEY_VARS,
)


class TestValidators:
    """Test individual validator functions."""

    def test_is_valid_url_http(self):
        assert is_valid_url("http://localhost:8080") == (True, "")

    def test_is_valid_url_https(self):
        assert is_valid_url("https://api.openai.com/v1") == (True, "")

    def test_is_valid_url_wss(self):
        assert is_valid_url("wss://example.com/ws") == (True, "")

    def test_is_valid_url_empty(self):
        assert is_valid_url("") == (True, "")

    def test_is_valid_url_invalid(self):
        valid, msg = is_valid_url("not-a-url")
        assert valid is False
        assert "http" in msg

    def test_is_positive_integer_valid(self):
        assert is_positive_integer("9222") == (True, "")

    def test_is_positive_integer_zero(self):
        valid, _ = is_positive_integer("0")
        assert valid is False

    def test_is_positive_integer_negative(self):
        valid, _ = is_positive_integer("-5")
        assert valid is False

    def test_is_positive_integer_invalid(self):
        valid, _ = is_positive_integer("abc")
        assert valid is False

    def test_is_valid_log_level_valid(self):
        for level in ["debug", "info", "warning", "error", "critical"]:
            assert is_valid_log_level(level) == (True, "")
            assert is_valid_log_level(level.upper()) == (True, "")

    def test_is_valid_log_level_invalid(self):
        valid, _ = is_valid_log_level("verbose")
        assert valid is False

    def test_is_valid_boolean_valid(self):
        for val in ["true", "false", "True", "FALSE", "1", "0", "yes", "no"]:
            assert is_valid_boolean(val) == (True, "")

    def test_is_valid_boolean_invalid(self):
        valid, _ = is_valid_boolean("maybe")
        assert valid is False


class TestValidationResult:
    """Test ValidationResult class."""

    def test_empty_result(self):
        result = ValidationResult()
        assert result.has_fatal_errors is False
        assert result.has_warnings is False

    def test_fatal_error(self):
        result = ValidationResult()
        result.add("VAR", "message", is_fatal=True)
        assert result.has_fatal_errors is True
        assert result.has_warnings is False

    def test_warning(self):
        result = ValidationResult()
        result.add("VAR", "message", is_fatal=False)
        assert result.has_fatal_errors is False
        assert result.has_warnings is True

    def test_both(self):
        result = ValidationResult()
        result.add("VAR1", "fatal", is_fatal=True)
        result.add("VAR2", "warning", is_fatal=False)
        assert result.has_fatal_errors is True
        assert result.has_warnings is True
        assert len(result.errors) == 2


class TestConfigValidator:
    """Test ConfigValidator class."""

    def test_check_provider_openai_with_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("openai", is_default=True)
            assert validator.result.has_fatal_errors is False

    def test_check_provider_openai_missing_key_default(self):
        """Missing API key for default provider is FATAL."""
        with patch.dict(os.environ, {}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("openai", is_default=True)
            assert validator.result.has_fatal_errors is True
            assert any("OPENAI_API_KEY" in e.var_name for e in validator.result.errors)

    def test_check_provider_openai_missing_key_not_default(self):
        """Missing API key for non-default provider is a warning."""
        with patch.dict(os.environ, {}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("openai", is_default=False)
            assert validator.result.has_fatal_errors is False
            assert validator.result.has_warnings is True

    def test_check_provider_ollama_no_key_needed(self):
        """Ollama doesn't need an API key."""
        with patch.dict(os.environ, {}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("ollama", is_default=True)
            # Should have no API key errors
            assert not any("API_KEY" in e.var_name for e in validator.result.errors)

    def test_check_provider_azure_requires_endpoint(self):
        """Azure requires endpoint even with API key."""
        with patch.dict(os.environ, {"AZURE_OPENAI_API_KEY": "test"}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("azure_openai", is_default=True)
            assert validator.result.has_fatal_errors is True
            assert any("AZURE_OPENAI_ENDPOINT" in e.var_name for e in validator.result.errors)

    def test_check_provider_azure_complete(self):
        """Azure with all required config passes."""
        with patch.dict(os.environ, {
            "AZURE_OPENAI_API_KEY": "test",
            "AZURE_OPENAI_ENDPOINT": "https://my.azure.com"
        }, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("azure_openai", is_default=True)
            assert validator.result.has_fatal_errors is False

    def test_check_provider_ibm_requires_project_id(self):
        """IBM requires project ID."""
        with patch.dict(os.environ, {"IBM_API_KEY": "test"}, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("ibm", is_default=True)
            assert validator.result.has_fatal_errors is True
            assert any("IBM_PROJECT_ID" in e.var_name for e in validator.result.errors)

    def test_check_provider_ibm_complete(self):
        """IBM with all required config passes."""
        with patch.dict(os.environ, {
            "IBM_API_KEY": "test",
            "IBM_PROJECT_ID": "project-123"
        }, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("ibm", is_default=True)
            assert validator.result.has_fatal_errors is False

    def test_check_provider_invalid_endpoint(self):
        """Invalid endpoint URL is caught."""
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_ENDPOINT": "not-a-url"
        }, clear=True):
            validator = ConfigValidator()
            validator.check_provider_config("openai", is_default=True)
            assert any("OPENAI_ENDPOINT" in e.var_name for e in validator.result.errors)

    def test_check_browser_config_valid(self):
        with patch.dict(os.environ, {
            "BROWSER_CDP": "http://localhost:9222",
            "USE_OWN_BROWSER": "true",
            "BROWSER_DEBUGGING_PORT": "9222"
        }, clear=True):
            validator = ConfigValidator()
            validator.check_browser_config()
            assert len(validator.result.errors) == 0

    def test_check_browser_config_invalid_cdp(self):
        with patch.dict(os.environ, {"BROWSER_CDP": "not-a-url"}, clear=True):
            validator = ConfigValidator()
            validator.check_browser_config()
            assert any("BROWSER_CDP" in e.var_name for e in validator.result.errors)


class TestStartupValidation:
    """Test the main startup validation function."""

    def test_startup_with_valid_openai_config(self):
        """Valid OpenAI config should pass."""
        with patch.dict(os.environ, {
            "DEFAULT_LLM": "openai",
            "OPENAI_API_KEY": "sk-test123"
        }, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is False

    def test_startup_with_missing_default_api_key(self):
        """Missing API key for default provider should be fatal."""
        with patch.dict(os.environ, {"DEFAULT_LLM": "openai"}, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is True
            assert any("OPENAI_API_KEY" in e.var_name for e in result.errors)

    def test_startup_with_ollama_default(self):
        """Ollama as default should pass without API key."""
        with patch.dict(os.environ, {"DEFAULT_LLM": "ollama"}, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is False

    def test_startup_with_unknown_provider(self):
        """Unknown provider should be fatal."""
        with patch.dict(os.environ, {"DEFAULT_LLM": "unknown_provider"}, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is True
            assert any("DEFAULT_LLM" in e.var_name for e in result.errors)

    def test_startup_with_anthropic(self):
        """Anthropic with valid key should pass."""
        with patch.dict(os.environ, {
            "DEFAULT_LLM": "anthropic",
            "ANTHROPIC_API_KEY": "sk-ant-test"
        }, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is False

    def test_startup_with_google(self):
        """Google with valid key should pass."""
        with patch.dict(os.environ, {
            "DEFAULT_LLM": "google",
            "GOOGLE_API_KEY": "google-key"
        }, clear=True):
            result = validate_startup_config(fail_on_error=False)
            assert result.has_fatal_errors is False


class TestRuntimeValidation:
    """Test validate_provider_at_runtime function."""

    def test_runtime_with_api_key_param(self):
        """API key passed as parameter should work."""
        with patch.dict(os.environ, {}, clear=True):
            validate_provider_at_runtime("openai", api_key="sk-test")

    def test_runtime_with_env_api_key(self):
        """API key from environment should work."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            validate_provider_at_runtime("openai")

    def test_runtime_missing_api_key(self):
        """Missing API key should raise ValueError."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc:
                validate_provider_at_runtime("openai")
            assert "API key" in str(exc.value)
            assert "OPENAI_API_KEY" in str(exc.value)

    def test_runtime_ollama_no_key(self):
        """Ollama should work without API key."""
        with patch.dict(os.environ, {}, clear=True):
            validate_provider_at_runtime("ollama")

    def test_runtime_ibm_missing_project(self):
        """IBM missing project ID should raise."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc:
                validate_provider_at_runtime("ibm", api_key="test")
            assert "IBM_PROJECT_ID" in str(exc.value)

    def test_runtime_azure_missing_endpoint(self):
        """Azure missing endpoint should raise."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc:
                validate_provider_at_runtime("azure_openai", api_key="test")
            assert "AZURE_OPENAI_ENDPOINT" in str(exc.value)

    def test_runtime_invalid_endpoint(self):
        """Invalid endpoint URL should raise."""
        with patch.dict(os.environ, {"OPENAI_ENDPOINT": "bad-url"}, clear=True):
            with pytest.raises(ValueError) as exc:
                validate_provider_at_runtime("openai", api_key="sk-test")
            assert "Invalid" in str(exc.value)


class TestHelperFunctions:
    """Test helper functions."""

    def test_get_api_key_var_known(self):
        assert get_api_key_var("openai") == "OPENAI_API_KEY"
        assert get_api_key_var("anthropic") == "ANTHROPIC_API_KEY"
        assert get_api_key_var("OPENAI") == "OPENAI_API_KEY"  # case insensitive

    def test_get_api_key_var_unknown(self):
        assert get_api_key_var("custom") == "CUSTOM_API_KEY"

    def test_get_endpoint_var_known(self):
        assert get_endpoint_var("openai") == "OPENAI_ENDPOINT"
        assert get_endpoint_var("ollama") == "OLLAMA_ENDPOINT"

    def test_get_endpoint_var_unknown(self):
        assert get_endpoint_var("custom") == "CUSTOM_ENDPOINT"


class TestFormatErrors:
    """Test error formatting."""

    def test_format_empty(self):
        result = ValidationResult()
        assert format_errors(result) == ""

    def test_format_fatal(self):
        result = ValidationResult()
        result.add("TEST_VAR", "Missing required", is_fatal=True)
        output = format_errors(result)
        assert "FATAL" in output
        assert "TEST_VAR" in output

    def test_format_warning(self):
        result = ValidationResult()
        result.add("WARN_VAR", "Optional missing", is_fatal=False)
        output = format_errors(result)
        assert "Warning" in output
        assert "WARN_VAR" in output

    def test_format_both(self):
        result = ValidationResult()
        result.add("FATAL_VAR", "Required", is_fatal=True)
        result.add("WARN_VAR", "Optional", is_fatal=False)
        output = format_errors(result)
        assert "FATAL" in output
        assert "Warning" in output


class TestNoApiKeyProviders:
    """Verify the NO_API_KEY_PROVIDERS set is correct."""

    def test_ollama_in_no_key(self):
        assert "ollama" in NO_API_KEY_PROVIDERS

    def test_openai_not_in_no_key(self):
        assert "openai" not in NO_API_KEY_PROVIDERS

    def test_all_key_providers_have_vars(self):
        """All providers needing keys should have a var defined."""
        for provider in ["openai", "anthropic", "google", "deepseek"]:
            assert provider in PROVIDER_API_KEY_VARS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
