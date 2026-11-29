"""Explicit JSON contracts for the digit API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Pixel = Annotated[float, Field(strict=True, ge=0, le=16, allow_inf_nan=False)]


class DigitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: Annotated[list[Pixel], Field(
        min_length=64, max_length=64,
        description="8 by 8 grayscale image flattened row by row; 0=dark, 16=bright.",
    )]


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: Annotated[list[DigitInput], Field(min_length=1, max_length=32)]


class Prediction(BaseModel):
    digit: int = Field(ge=0, le=9)
    probability: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    model_version: str


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
