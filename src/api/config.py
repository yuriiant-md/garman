"""configs/service.yaml: the limits of the service (#50), read once at the start."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from src.agents.limits import Waiting
from src.observability.alert import AlertRule

SERVICE_CONFIG_PATH = Path("configs/service.yaml")


class RateLimit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requests: PositiveInt  # per key in one window
    window_s: PositiveInt


class ServiceConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rate_limit: RateLimit
    daily_budget_usd: float = Field(gt=0)  # per key per UTC day
    cache_ttl_s: PositiveInt
    waiting: Waiting
    # Retry-After of a 503 when every model of the chain is down (#52)
    unavailable_retry_s: PositiveInt
    alert: AlertRule = AlertRule()  # when the main model failing is told to a human (#54)
    job_ttl_s: PositiveInt = 7 * 86400  # how long a contract upload's job is kept (#55)


def load_service_config(path: Path = SERVICE_CONFIG_PATH) -> ServiceConfig:
    """The config, or a ValueError that names the file and what is wrong in it."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return ServiceConfig.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from error
