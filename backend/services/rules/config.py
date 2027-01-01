from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool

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


class RulesConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    version: str = Field(min_length=1)
    graph_escalation_enabled: StrictBool = False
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
