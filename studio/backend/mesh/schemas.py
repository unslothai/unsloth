# SPDX-License-Identifier: MIT-0

from pydantic import BaseModel, Field, field_validator


class MeshNodeRegister(BaseModel):
    display_name: str = Field(min_length = 1, max_length = 100)
    base_url: str = Field(min_length = 1)
    encrypted_api_key: str | None = None
    models: list[str] = Field(default_factory = list)
    shared: bool = False

    @field_validator("display_name", "base_url")
    @classmethod
    def _trim(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value cannot be empty")
        return value

    @field_validator("models")
    @classmethod
    def _model_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value for raw in values if (value := raw.strip())))


class MeshModelAction(BaseModel):
    model: str = Field(min_length = 1)

    @field_validator("model")
    @classmethod
    def _trim_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Model cannot be empty")
        return value
