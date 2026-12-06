"""configs/guardrails.yaml (#53), read once at the start: a broken rule stops the start."""

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from src.guardrails.injection import InjectionRules

GUARDRAILS_PATH = Path("configs/guardrails.yaml")


class GuardrailsFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: PositiveInt
    injection: dict[str, str] = Field(min_length=1)  # rule name → regular expression
    leak_min_words: PositiveInt  # words of the system prompt in a row that make a leak


@dataclass(frozen=True)
class Guardrails:
    version: int
    injection: InjectionRules
    leak_min_words: int


def load_guardrails(path: Path = GUARDRAILS_PATH) -> Guardrails:
    """The guardrails, or a ValueError that names the file and what is wrong in it."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        parsed = GuardrailsFile.model_validate(data)
        rules = InjectionRules.compile(parsed.injection)
    except (ValidationError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return Guardrails(version=parsed.version, injection=rules, leak_min_words=parsed.leak_min_words)
