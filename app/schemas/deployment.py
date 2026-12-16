"""Pydantic schemas for Stage 10 model deployment management."""

import math
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from app.models.enums import DeploymentStatus, DeploymentStrategy


class DeployRequest(BaseModel):
    """Input payload for POST /api/v1/models/{id}/deploy."""

    strategy: Literal["full", "canary", "shadow"] = Field(
        ...,
        description="Deployment rollout strategy: 'full', 'canary', or 'shadow'.",
        examples=["canary"],
    )
    environment: str = Field(
        default="production",
        min_length=1,
        max_length=50,
        description="Target deployment environment.",
        examples=["production"],
    )
    version_tag: str | None = Field(
        default=None,
        description="Target version tag for 'full' deployment (or alias for primary_version_tag).",
        examples=["v1.0.0"],
    )
    primary_version_tag: str | None = Field(
        default=None,
        description="Primary production model version tag receiving live responses.",
        examples=["v1.0.0"],
    )
    canary_version_tag: str | None = Field(
        default=None,
        description="Candidate version tag for 'canary' traffic split or 'shadow' mirroring.",
        examples=["v2.0.0"],
    )
    shadow_version_tag: str | None = Field(
        default=None,
        description="Alias for canary_version_tag when strategy='shadow'.",
        examples=["v2.0.0"],
    )
    primary_traffic_percentage: float | None = Field(
        default=None,
        description="Percentage of traffic routed to primary version (0.0 to 100.0).",
        examples=[90.0],
    )
    canary_traffic_percentage: float | None = Field(
        default=None,
        description="Percentage of traffic routed to canary version (0.0 to 100.0).",
        examples=[10.0],
    )
    traffic_split: float | None = Field(
        default=None,
        description="Direct primary traffic percentage (0.0 to 100.0; canary receives 100 - traffic_split).",
        examples=[90.0],
    )

    @field_validator("strategy", mode="before")
    @classmethod
    def normalize_strategy(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip().lower()
            if not stripped:
                raise PydanticCustomError("value_error", "environment must not be blank.")
            return stripped
        return value

    @field_validator(
        "version_tag",
        "primary_version_tag",
        "canary_version_tag",
        "shadow_version_tag",
        mode="before",
    )
    @classmethod
    def strip_optional_tag(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator(
        "primary_traffic_percentage",
        "canary_traffic_percentage",
        "traffic_split",
    )
    @classmethod
    def validate_finite_percentage(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise PydanticCustomError("value_error", "Traffic percentage must be a finite number.")
        return value

    @model_validator(mode="after")
    def validate_strategy_and_traffic(self) -> "DeployRequest":
        # Reconcile primary version alias
        if (
            self.version_tag is not None
            and self.primary_version_tag is not None
            and self.version_tag != self.primary_version_tag
        ):
            raise PydanticCustomError(
                "value_error",
                "version_tag and primary_version_tag cannot specify different versions.",
            )
        resolved_primary = self.primary_version_tag or self.version_tag
        self.primary_version_tag = resolved_primary

        # Reconcile candidate (canary/shadow) version alias
        if (
            self.canary_version_tag is not None
            and self.shadow_version_tag is not None
            and self.canary_version_tag != self.shadow_version_tag
        ):
            raise PydanticCustomError(
                "value_error",
                "canary_version_tag and shadow_version_tag cannot specify different versions.",
            )
        resolved_candidate = self.canary_version_tag or self.shadow_version_tag
        self.canary_version_tag = resolved_candidate

        # Validate percentage bounds when provided
        for field_name, val in (
            ("primary_traffic_percentage", self.primary_traffic_percentage),
            ("canary_traffic_percentage", self.canary_traffic_percentage),
            ("traffic_split", self.traffic_split),
        ):
            if val is not None and (val < 0.0 or val > 100.0):
                raise PydanticCustomError(
                    "value_error",
                    "{field_name} must be between 0.0 and 100.0 (got {val}).",
                    {"field_name": field_name, "val": val},
                )

        if (
            self.primary_traffic_percentage is not None
            and self.canary_traffic_percentage is not None
            and abs((self.primary_traffic_percentage + self.canary_traffic_percentage) - 100.0)
            > 1e-6
        ):
            raise PydanticCustomError(
                "value_error",
                "primary_traffic_percentage + canary_traffic_percentage must equal 100.0.",
            )

        # Compute effective primary percentage if any split parameter was provided
        inferred_primary: float | None = None
        if self.primary_traffic_percentage is not None:
            inferred_primary = float(self.primary_traffic_percentage)
        elif self.canary_traffic_percentage is not None:
            inferred_primary = float(100.0 - self.canary_traffic_percentage)

        if self.traffic_split is not None:
            if inferred_primary is not None and abs(self.traffic_split - inferred_primary) > 1e-6:
                raise PydanticCustomError(
                    "value_error",
                    "traffic_split conflicts with primary_traffic_percentage / canary_traffic_percentage.",
                )
            inferred_primary = float(self.traffic_split)

        if self.strategy == "full":
            if resolved_primary is None:
                raise PydanticCustomError(
                    "value_error",
                    "full deployment requires 'version_tag' or 'primary_version_tag'.",
                )
            if resolved_candidate is not None:
                raise PydanticCustomError(
                    "value_error",
                    "full deployment must not specify canary_version_tag or shadow_version_tag.",
                )
            if inferred_primary is not None and abs(inferred_primary - 100.0) > 1e-6:
                raise PydanticCustomError(
                    "value_error",
                    "full deployment requires 100% traffic to the primary version.",
                )
            self.traffic_split = 100.0
            self.primary_traffic_percentage = 100.0
            self.canary_traffic_percentage = 0.0
            return self

        if self.strategy == "canary":
            if resolved_candidate is None:
                raise PydanticCustomError(
                    "value_error",
                    "canary deployment requires 'canary_version_tag'.",
                )
            if resolved_primary is not None and resolved_primary == resolved_candidate:
                raise PydanticCustomError(
                    "value_error",
                    "canary deployment requires distinct primary and canary versions.",
                )
            if inferred_primary is None:
                raise PydanticCustomError(
                    "value_error",
                    "canary deployment requires 'canary_traffic_percentage', "
                    "'primary_traffic_percentage', or 'traffic_split'.",
                )
            if inferred_primary <= 0.0 or inferred_primary >= 100.0:
                raise PydanticCustomError(
                    "value_error",
                    "canary deployment traffic split must be strictly between 0.0 and 100.0 "
                    "(use 'full' strategy for 100% traffic).",
                )
            self.traffic_split = round(inferred_primary, 4)
            self.primary_traffic_percentage = round(inferred_primary, 4)
            self.canary_traffic_percentage = round(100.0 - inferred_primary, 4)
            return self

        # strategy == "shadow"
        if resolved_candidate is None:
            raise PydanticCustomError(
                "value_error",
                "shadow deployment requires 'shadow_version_tag' or 'canary_version_tag'.",
            )
        if resolved_primary is not None and resolved_primary == resolved_candidate:
            raise PydanticCustomError(
                "value_error",
                "shadow deployment requires distinct primary and shadow versions.",
            )
        if inferred_primary is not None and abs(inferred_primary - 100.0) > 1e-6:
            raise PydanticCustomError(
                "value_error",
                "shadow deployment always returns 100% primary responses (traffic_split must be 100.0).",
            )
        self.traffic_split = 100.0
        self.primary_traffic_percentage = 100.0
        self.canary_traffic_percentage = 0.0
        return self


class DeploymentResponse(BaseModel):
    """Response contract representing a deployment configuration."""

    id: uuid.UUID
    model_id: uuid.UUID
    environment: str
    status: DeploymentStatus
    strategy: DeploymentStrategy
    requested_strategy: Literal["full", "canary", "shadow"]
    primary_version_id: uuid.UUID
    primary_version_tag: str
    canary_version_id: uuid.UUID | None = None
    canary_version_tag: str | None = None
    shadow_version_id: uuid.UUID | None = None
    shadow_version_tag: str | None = None
    traffic_split: float = Field(
        ...,
        description="Percentage of live traffic routed to primary version (0.0 to 100.0).",
    )
    primary_traffic_percentage: float
    canary_traffic_percentage: float
    idempotency_key: str | None = None
    idempotent_replay: bool = False
    previous_deployment_id: uuid.UUID | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DeploymentListResponse(BaseModel):
    """Response contract for GET /api/v1/models/{id}/deployments."""

    model_id: uuid.UUID
    model_name: str
    active_deployment: DeploymentResponse | None = None
    history: list[DeploymentResponse] = Field(default_factory=list)
