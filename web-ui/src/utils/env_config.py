"""
Centralized environment variable and runtime configuration validation.

This module provides validation of required configuration at application startup,
failing fast with clear error messages if configuration is missing or invalid.
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


@dataclass
class ConfigVar:
    """Definition of an environment variable configuration."""
    name: str
    description: str
    required: bool = False
    default: Optional[str] = None
    validator: Optional[Callable[[str], Tuple[bool, str]]] = None


@dataclass 
class ConfigError:
    """Represents a configuration validation error."""
    var_name: str
    message: str
    is_fatal: bool


@dataclass
class ValidationResult:
    """Result of configuration validation."""
    errors: List[ConfigError] = field(default_factory=list)
    
    @property
    def has_fatal_errors(self) -> bool:
        return any(e.is_fatal for e in self.errors)
    
    @property
    def has_warnings(self) -> bool:
        return any(not e.is_fatal for e in self.errors)
    
    def add(self, var_name: str, message: str, is_fatal: bool = True):
        self.errors.append(ConfigError(var_name, message, is_fatal))


def is_valid_url(value: str) -> Tuple[bool, str]:
    """Validate that a value looks like a URL."""
    if not value:
        return True, ""
    if not (value.startswith("http://") or value.startswith("https://") or 
            value.startswith("ws://") or value.startswith("wss://")):
        return False, "must start with http://, https://, ws://, or wss://"
    return True, ""


def is_positive_integer(value: str) -> Tuple[bool, str]:
    """Validate that a value is a positive integer."""
    try:
        n = int(value)
        if n <= 0:
            return False, f"must be positive, got {n}"
        return True, ""
    except ValueError:
        return False, f"must be an integer, got '{value}'"


def is_valid_log_level(value: str) -> Tuple[bool, str]:
    """Validate log level."""
    valid = {"debug", "info", "warning", "error", "critical"}
    if value.lower() not in valid:
        return False, f"must be one of: {', '.join(sorted(valid))}"
    return True, ""


def is_valid_boolean(value: str) -> Tuple[bool, str]:
    """Validate boolean-like string."""
    valid = {"true", "false", "1", "0", "yes", "no"}
    if value.lower() not in valid:
        return False, "must be true/false, yes/no, or 1/0"
    return True, ""


# Providers that don't require an API key
NO_API_KEY_PROVIDERS = {"ollama", "bedrock"}

# Provider -> API key env var name
PROVIDER_API_KEY_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "azure_openai": "AZURE_OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "alibaba": "ALIBABA_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "unbound": "UNBOUND_API_KEY",
    "siliconflow": "SiliconFLOW_API_KEY",
    "ibm": "IBM_API_KEY",
    "grok": "GROK_API_KEY",
    "modelscope": "MODELSCOPE_API_KEY",
}

# Provider -> endpoint env var with optional default
PROVIDER_ENDPOINTS: Dict[str, Tuple[str, Optional[str]]] = {
    "openai": ("OPENAI_ENDPOINT", "https://api.openai.com/v1"),
    "anthropic": ("ANTHROPIC_ENDPOINT", "https://api.anthropic.com"),
    "azure_openai": ("AZURE_OPENAI_ENDPOINT", None),  # Required, no default
    "deepseek": ("DEEPSEEK_ENDPOINT", "https://api.deepseek.com"),
    "ollama": ("OLLAMA_ENDPOINT", "http://localhost:11434"),
    "mistral": ("MISTRAL_ENDPOINT", "https://api.mistral.ai/v1"),
    "alibaba": ("ALIBABA_ENDPOINT", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    "moonshot": ("MOONSHOT_ENDPOINT", "https://api.moonshot.cn/v1"),
    "unbound": ("UNBOUND_ENDPOINT", "https://api.getunbound.ai"),
    "siliconflow": ("SiliconFLOW_ENDPOINT", "https://api.siliconflow.cn/v1/"),
    "ibm": ("IBM_ENDPOINT", "https://us-south.ml.cloud.ibm.com"),
    "grok": ("GROK_ENDPOINT", "https://api.x.ai/v1"),
    "modelscope": ("MODELSCOPE_ENDPOINT", None),
}

# Providers with additional required config
PROVIDER_EXTRA_REQUIRED: Dict[str, List[str]] = {
    "ibm": ["IBM_PROJECT_ID"],
    "azure_openai": ["AZURE_OPENAI_ENDPOINT"],
}


class ConfigValidator:
    """Validates environment configuration."""
    
    def __init__(self):
        self.result = ValidationResult()
        self._checked: Set[str] = set()
    
    def _check_env(self, var_name: str, required: bool = False, 
                   default: Optional[str] = None,
                   validator: Optional[Callable[[str], Tuple[bool, str]]] = None,
                   description: str = "") -> Optional[str]:
        """Check an environment variable and return its effective value."""
        if var_name in self._checked:
            return os.getenv(var_name, "") or default
        self._checked.add(var_name)
        
        value = os.getenv(var_name, "")
        effective = value or default
        
        if required and not effective:
            self.result.add(
                var_name,
                f"Required: {description}" if description else f"Required but not set",
                is_fatal=True
            )
            return None
        
        if effective and validator:
            is_valid, error_msg = validator(effective)
            if not is_valid:
                self.result.add(
                    var_name,
                    f"Invalid value '{effective}': {error_msg}",
                    is_fatal=required
                )
        
        return effective
    
    def check_provider_config(self, provider: str, is_default: bool = False) -> None:
        """
        Validate all configuration required for a specific LLM provider.
        
        Args:
            provider: The provider name (e.g., 'openai', 'anthropic')
            is_default: If True, missing config is a fatal error (blocks startup)
        """
        provider = provider.lower()
        context = "default provider" if is_default else "provider"
        
        # Check API key (unless provider doesn't need one)
        if provider not in NO_API_KEY_PROVIDERS:
            api_key_var = PROVIDER_API_KEY_VARS.get(provider, f"{provider.upper()}_API_KEY")
            api_key = os.getenv(api_key_var, "")
            
            if not api_key:
                self.result.add(
                    api_key_var,
                    f"API key required for {context} '{provider}'. "
                    f"Set {api_key_var} in environment or .env file.",
                    is_fatal=is_default
                )
        
        # Check endpoint if provider has one configured
        if provider in PROVIDER_ENDPOINTS:
            endpoint_var, endpoint_default = PROVIDER_ENDPOINTS[provider]
            endpoint = os.getenv(endpoint_var, "")
            
            # Some providers require endpoint with no default (e.g., azure_openai)
            if not endpoint and endpoint_default is None and provider in PROVIDER_EXTRA_REQUIRED:
                if endpoint_var in PROVIDER_EXTRA_REQUIRED.get(provider, []):
                    self.result.add(
                        endpoint_var,
                        f"Endpoint required for {context} '{provider}'",
                        is_fatal=is_default
                    )
            
            # Validate endpoint format if set
            if endpoint:
                is_valid, error_msg = is_valid_url(endpoint)
                if not is_valid:
                    self.result.add(
                        endpoint_var,
                        f"Invalid endpoint URL: {error_msg}",
                        is_fatal=is_default
                    )
        
        # Check provider-specific extra requirements
        if provider in PROVIDER_EXTRA_REQUIRED:
            for extra_var in PROVIDER_EXTRA_REQUIRED[provider]:
                if extra_var.endswith("_ENDPOINT"):
                    continue  # Already handled above
                value = os.getenv(extra_var, "")
                if not value:
                    self.result.add(
                        extra_var,
                        f"Required for {context} '{provider}'",
                        is_fatal=is_default
                    )
    
    def check_app_config(self) -> None:
        """Check application-level configuration."""
        self._check_env(
            "BROWSER_USE_LOGGING_LEVEL",
            default="info",
            validator=is_valid_log_level,
            description="Logging level"
        )
        
        self._check_env(
            "ANONYMIZED_TELEMETRY",
            default="false",
            validator=is_valid_boolean
        )
    
    def check_browser_config(self) -> None:
        """Check browser configuration for validity (not presence)."""
        # These are optional but should be valid if set
        cdp = os.getenv("BROWSER_CDP", "")
        if cdp:
            is_valid, msg = is_valid_url(cdp)
            if not is_valid:
                self.result.add("BROWSER_CDP", f"Invalid URL: {msg}", is_fatal=False)
        
        port = os.getenv("BROWSER_DEBUGGING_PORT", "")
        if port:
            is_valid, msg = is_positive_integer(port)
            if not is_valid:
                self.result.add("BROWSER_DEBUGGING_PORT", f"Invalid: {msg}", is_fatal=False)
        
        for var in ["USE_OWN_BROWSER", "KEEP_BROWSER_OPEN"]:
            val = os.getenv(var, "")
            if val:
                is_valid, msg = is_valid_boolean(val)
                if not is_valid:
                    self.result.add(var, f"Invalid: {msg}", is_fatal=False)


def format_errors(result: ValidationResult) -> str:
    """Format validation errors for display."""
    lines = []
    
    fatal = [e for e in result.errors if e.is_fatal]
    warnings = [e for e in result.errors if not e.is_fatal]
    
    if fatal:
        lines.append("")
        lines.append("=" * 70)
        lines.append("FATAL: Missing required configuration - application cannot start")
        lines.append("=" * 70)
        for err in fatal:
            lines.append(f"  [{err.var_name}] {err.message}")
    
    if warnings:
        lines.append("")
        lines.append("-" * 70)
        lines.append("Warnings (may cause issues at runtime):")
        lines.append("-" * 70)
        for err in warnings:
            lines.append(f"  [{err.var_name}] {err.message}")
    
    if lines:
        lines.append("")
        lines.append("=" * 70)
        lines.append("Configure these in your .env file or environment variables.")
        lines.append("Use --skip-config-validation to bypass this check.")
        lines.append("=" * 70)
        lines.append("")
    
    return "\n".join(lines)


def validate_startup_config(fail_on_error: bool = True) -> ValidationResult:
    """
    Validate configuration required for application startup.
    
    The default LLM provider MUST have valid configuration or the app
    will fail at runtime anyway. Better to fail fast with a clear message.
    
    Args:
        fail_on_error: Exit process if fatal errors found
    
    Returns:
        ValidationResult with any errors found
    """
    validator = ConfigValidator()
    
    # Check basic app config
    validator.check_app_config()
    validator.check_browser_config()
    
    # The critical part: validate the DEFAULT provider completely
    # This is what will be used when the user clicks "Run" without changing settings
    default_provider = os.getenv("DEFAULT_LLM", "openai").lower()
    
    # Validate DEFAULT_LLM is a known provider
    from src.utils.config import model_names
    if default_provider not in model_names:
        validator.result.add(
            "DEFAULT_LLM",
            f"Unknown provider '{default_provider}'. "
            f"Valid providers: {', '.join(sorted(model_names.keys()))}",
            is_fatal=True
        )
    else:
        # Validate all config needed for the default provider
        validator.check_provider_config(default_provider, is_default=True)
    
    result = validator.result
    
    if result.errors:
        print(format_errors(result), file=sys.stderr)
        
        if fail_on_error and result.has_fatal_errors:
            sys.exit(1)
    
    return result


def validate_provider_at_runtime(provider: str, api_key: Optional[str] = None) -> None:
    """
    Validate configuration for a provider selected at runtime.
    
    Args:
        provider: The LLM provider name
        api_key: Optional API key from UI (overrides env var)
    
    Raises:
        ValueError: If required configuration is missing
    """
    provider = provider.lower()
    errors = []
    
    # Check API key
    if provider not in NO_API_KEY_PROVIDERS:
        if not api_key:
            api_key_var = PROVIDER_API_KEY_VARS.get(provider, f"{provider.upper()}_API_KEY")
            api_key = os.getenv(api_key_var, "")
        
        if not api_key:
            api_key_var = PROVIDER_API_KEY_VARS.get(provider, f"{provider.upper()}_API_KEY")
            errors.append(
                f"API key required for '{provider}'. "
                f"Set {api_key_var} or provide it in the UI."
            )
    
    # Check endpoint validity
    if provider in PROVIDER_ENDPOINTS:
        endpoint_var, endpoint_default = PROVIDER_ENDPOINTS[provider]
        endpoint = os.getenv(endpoint_var, "")
        
        if endpoint:
            is_valid, msg = is_valid_url(endpoint)
            if not is_valid:
                errors.append(f"Invalid {endpoint_var}: {msg}")
        elif endpoint_default is None and provider in PROVIDER_EXTRA_REQUIRED:
            if endpoint_var in PROVIDER_EXTRA_REQUIRED.get(provider, []):
                errors.append(f"{endpoint_var} is required for '{provider}'")
    
    # Check extra requirements
    if provider in PROVIDER_EXTRA_REQUIRED:
        for var in PROVIDER_EXTRA_REQUIRED[provider]:
            if var.endswith("_ENDPOINT"):
                continue
            if not os.getenv(var, ""):
                errors.append(f"{var} is required for '{provider}'")
    
    if errors:
        raise ValueError("\n".join(errors))


def get_api_key_var(provider: str) -> str:
    """Get the environment variable name for a provider's API key."""
    return PROVIDER_API_KEY_VARS.get(provider.lower(), f"{provider.upper()}_API_KEY")


def get_endpoint_var(provider: str) -> str:
    """Get the environment variable name for a provider's endpoint."""
    provider = provider.lower()
    if provider in PROVIDER_ENDPOINTS:
        return PROVIDER_ENDPOINTS[provider][0]
    return f"{provider.upper()}_ENDPOINT"
