"""Configuration loading: config/settings.yaml + environment variables (.env).

Kept intentionally simple (no pydantic-settings dependency): a thin recursive
attribute-access wrapper over the parsed YAML, plus a couple of typed env
overrides for things people commonly want to override without editing YAML.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
import os

import yaml
from dotenv import load_dotenv


class Config(Mapping):
    """Recursive dict wrapper allowing both config['a']['b'] and config.a.b access.

    Implements the full read-only Mapping protocol (not just __getitem__) so
    that plain-dict operations like `dict(config.some_section)` or
    `for k in config.some_section` work correctly — without __iter__/__len__,
    Python silently falls back to legacy integer-indexed iteration via
    __getitem__, which raises confusing errors on a string-keyed mapping.
    """

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(f"No config key '{name}'") from exc
        if isinstance(value, dict):
            return Config(value)
        return value

    def __getitem__(self, name: str) -> Any:
        return self.__getattr__(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def get(self, name: str, default: Any = None) -> Any:
        value = self._data.get(name, default)
        if isinstance(value, dict):
            return Config(value)
        return value

    def to_dict(self) -> dict[str, Any]:
        return self._data

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


def load_settings(config_path: str | Path = DEFAULT_CONFIG_PATH, env_path: str | Path = ".env") -> Config:
    load_dotenv(dotenv_path=env_path, override=False)

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found at {config_path}. Copy config/settings.yaml or pass --config."
        )

    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # A handful of env-var overrides for convenience (documented in .env.example).
    if os.environ.get("LLM_PROVIDER"):
        data.setdefault("llm", {})["provider"] = os.environ["LLM_PROVIDER"]
    if os.environ.get("LLM_MODEL"):
        data.setdefault("llm", {})["model"] = os.environ["LLM_MODEL"]
    if os.environ.get("WHISPER_MODEL"):
        data.setdefault("transcription", {})["model_size"] = os.environ["WHISPER_MODEL"]
    if os.environ.get("LOG_LEVEL"):
        data.setdefault("logging", {})["level"] = os.environ["LOG_LEVEL"]

    return Config(data)


_PROVIDER_ENV_VARS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def get_api_key(provider: str = "openai") -> str:
    env_var = _PROVIDER_ENV_VARS.get(provider, "OPENAI_API_KEY")
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(
            f"{env_var} is not set (required for llm.provider: {provider}). "
            "Copy .env.example to .env and add your key, or export it in your shell."
        )
    return key
