import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal

class Settings(BaseSettings):
    """Application configuration settings."""

    # server settings
    grpc_port: int = Field(49094, description="gRPC server port")
    grpc_max_workers: int = Field(10, description="Maximum number of gRPC workers")

    # model settings
    model_name: str = Field("graphsage", description="Model name to use")
    model_version: str = Field("v1", description="Model version to load")
    model_path: Path = Field(Path("./models"), description="Path to model directory")

    # logging settings
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    log_format: Literal["json", "console"] = Field(
        default="json", description="Log output format"
    )

_settings: Settings | None = None

def get_settings() -> Settings:
    """Get application settings, loading them if necessary."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

def reload_settings() -> Settings:
    """Reload application settings from environment variables."""
    global _settings
    _settings = Settings()
    return _settings