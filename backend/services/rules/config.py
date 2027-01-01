from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "rules.yaml"
)


class RuleCondition(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    feature: str = Field(min_length=1)
    operator: Literal["gte", "lte", "eq"]
    threshold: float = Field(allow_inf_nan=False)


class FeatureRuleConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    enabled: StrictBool
    typology: Literal[
        "fan-in",
        "fan-out",
        "cycle",
        "gather-scatter",
        "scatter-gather",
        "bipartite",
        "stack",
    ]
    subject: Literal["sender", "receiver"] = "sender"
    conditions: tuple[RuleCondition, ...] = Field(
        min_length=1
    )



class GraphWindowConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    enabled: StrictBool
    window_seconds: int = Field(
        gt=0,
        strict=True,
    )


class DegreeRuleConfig(GraphWindowConfig):
    min_unique_accounts: int = Field(
        ge=2,
        strict=True,
    )


class PassThroughRuleConfig(GraphWindowConfig):
    min_ratio: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    max_ratio: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_ratio_range(self):
        if self.min_ratio > self.max_ratio:
            raise ValueError(
                "Invalid pass-through ratio range."
            )

        return self


class DormantRuleConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    enabled: StrictBool
    min_idle_seconds: int = Field(
        gt=0,
        strict=True,
    )


class ReciprocalRuleConfig(GraphWindowConfig):
    min_reciprocal_pairs: int = Field(
        ge=2,
        strict=True,
    )


class GraphRulesConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    fan_in: DegreeRuleConfig
    fan_out: DegreeRuleConfig
    rapid_pass_through: PassThroughRuleConfig
    dormant_reactivation: DormantRuleConfig
    repeated_reciprocal: ReciprocalRuleConfig


class RulesConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    version: str = Field(min_length=1)
    graph_escalation_enabled: StrictBool = False
    graph_rules: GraphRulesConfig
    feature_rules: dict[str, FeatureRuleConfig] = Field(
        min_length=1
    )


def load_rules_config(
    path: Path | None = None,
) -> RulesConfig:
    config_path = path or DEFAULT_CONFIG

    data = yaml.safe_load(
        config_path.read_text(encoding="utf-8-sig")
    )

    return RulesConfig.model_validate(data)
