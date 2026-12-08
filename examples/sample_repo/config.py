"""Environment and runtime configuration loader."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AppConfig:
    """Application settings container."""

    host: str = "127.0.0.1"
    port: int = 8080
    debug: bool = False


def parse_env_bool(raw_value: str) -> bool:
    """Convert common truthy environment strings into a boolean."""
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(lines: list[str]) -> AppConfig:
    """Build AppConfig from key=value configuration lines."""
    cfg = AppConfig()
    for line in lines:
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        if key == "HOST":
            cfg.host = val
        elif key == "PORT":
            cfg.port = int(val)
        elif key == "DEBUG":
            cfg.debug = parse_env_bool(val)
    return cfg
