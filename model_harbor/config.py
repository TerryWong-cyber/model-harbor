from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Capability = Literal["chat", "embedding", "rerank", "decision"]


class ModelRoute(BaseModel):
    url: str
    owned_by: str = "local"
    capability: Capability = "chat"
    upstream_model: str | None = None
    embedding_model: str | None = None
    api_key: str | None = Field(None, repr=False)

    @model_validator(mode="after")
    def validate_url(self):
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Model URL must be an HTTP(S) base URL")
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("Model URL cannot contain credentials, query or fragment")
        self.url = self.url.rstrip("/")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HARBOR_", env_file=".env", extra="ignore")

    management_enabled: bool = False
    management_key: str = Field("", repr=False)
    runtime_dir: str = ".harbor"
    model_roots: list[str] = Field(default_factory=list)
    engine_stop_timeout_seconds: float = Field(15, gt=0)
    engine_poll_seconds: float = Field(1, gt=0)

    host: str = "127.0.0.1"
    port: int = Field(5057, ge=1, le=65535)
    default_model: str = "qwen3-8b"
    models: dict[str, ModelRoute] = Field(
        default_factory=lambda: {
            "qwen3-8b": ModelRoute(url="http://127.0.0.1:5058"),
            "qwen3.5-9b": ModelRoute(url="http://127.0.0.1:5059"),
            "qwen3.8-27b-fp8": ModelRoute(url="http://127.0.0.1:5060"),
            "qwen3-vl-8b-instruct": ModelRoute(url="http://127.0.0.1:5058"),
        }
    )
    api_keys: list[str] = Field(default_factory=list)
    cors_origins: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(600, gt=0)
    health_timeout_seconds: float = Field(5, gt=0)
    max_concurrency: int = Field(16, ge=1, le=256)
    max_batch_items: int = Field(256, ge=1)
    max_request_bytes: int = Field(96 * 1024 * 1024, ge=1)
    max_image_bytes: int = Field(64 * 1024 * 1024, ge=1)
    max_image_pixels: int = Field(8192 * 8192, ge=1)
    max_request_pixels: int = Field(64 * 1024 * 1024, ge=1)
    max_images_per_prompt: int = Field(10, ge=1)
    # Exact trusted hostnames only; redirects are never followed.
    image_allowed_hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_models(self):
        if self.management_enabled and not self.management_key:
            raise ValueError("management_key is required when model management is enabled")
        if self.default_model not in self.models and not self.management_enabled:
            raise ValueError("default_model must be registered in models")
        if any(not name.strip() for name in self.models):
            raise ValueError("Model names cannot be blank")
        if any(not key for key in self.api_keys):
            raise ValueError("API keys cannot be empty")
        return self
