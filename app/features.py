import re
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from . import config


class Feature(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    type: Literal["regex", "section", "keywords", "first_line", "label"] = "section"
    regex: str | None = None
    headers: list[str] = []
    keywords: list[str] = []
    description: str = ""
    sensitive: bool = False  # disamarkan saat dikirim ke LLM
    examples: list[str] = []  # contoh isi, membantu model similarity
    weight: int = Field(5, ge=1, le=10)

    @field_validator("regex")
    @classmethod
    def valid_regex(cls, v):
        if v:
            try:
                re.compile(v)
            except re.error as e:
                raise ValueError(f"regex tidak valid: {e}")
        return v


def load() -> list[Feature]:
    raw = yaml.safe_load(config.FEATURES_FILE.read_text(encoding="utf-8")) or {}
    return [Feature(**f) for f in raw.get("features", [])]


def save(features: list[Feature]) -> None:
    data = {"features": [f.model_dump(exclude_defaults=True) | {"type": f.type, "weight": f.weight} for f in features]}
    config.FEATURES_FILE.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
