from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, model_validator


class Scaling(BaseModel):
    mean: List[float]
    scale: List[float]


class Manifest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    version: str
    architecture: str
    framework_versions: Dict[str, str]
    hidden_dim: int
    embedding_dim: int
    classifier_dims: List[int]
    node_feature_names: List[str]
    edge_feature_names: List[str]
    log_node_features: List[str]
    node_scaling: Scaling
    edge_scaling: Scaling
    node_feature_mode: Literal["train_static_aggregates", "subgraph_local"]
    static_node_feature_table: Optional[str] = None
    training: Dict[str, Any]
    reported_metrics: Dict[str, float]

    @model_validator(mode="after")
    def check(self):
        for names, scaling in ((self.node_feature_names, self.node_scaling),
                               (self.edge_feature_names, self.edge_scaling)):
            if not len(names) == len(scaling.mean) == len(scaling.scale):
                raise ValueError("Scaling values do not match the feature names")
        if self.node_feature_mode == "train_static_aggregates" and not self.static_node_feature_table:
            raise ValueError("train_static_aggregates needs static_node_feature_table")
        return self
