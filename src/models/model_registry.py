"""Lazy model registry.

Optional libraries are never imported merely to list or run another model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module, util
from typing import Any

from src.models.base_model import BaseModel


@dataclass(frozen=True)
class ModelSpec:
    import_path: str | None
    dependency: str | None = None
    implemented: bool = True
    note: str = ""

    @property
    def available(self) -> bool:
        dependency_ready = (
            self.dependency is None or util.find_spec(self.dependency) is not None
        )
        return self.implemented and self.import_path is not None and dependency_ready


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "naive": ModelSpec("src.models.naive_model:NaiveModel"),
    "lightgbm": ModelSpec("src.models.lightgbm_model:LightGBMModel", "lightgbm"),
    "xgboost": ModelSpec("src.models.xgboost_model:XGBoostModel", "xgboost"),
    "catboost": ModelSpec("src.models.catboost_model:CatBoostModel", "catboost"),
    "hurdle": ModelSpec("src.models.hurdle_model:HurdleModel", "lightgbm"),
    "hurdle_xgboost": ModelSpec("src.models.hurdle_model:HurdleModel", "xgboost"),
    "tabnet": ModelSpec("src.models.tabnet_model:TabNetModel", "pytorch_tabnet"),
    "hurdle_tabnet": ModelSpec("src.models.hurdle_model:HurdleModel", "pytorch_tabnet"),
    "fttransformer": ModelSpec(
        "src.models.fttransformer_model:FTTransformerModel", "torch"
    ),
    "tabpfn": ModelSpec(
        None, "tabpfn", False, "not suitable for the full panel without sampling"
    ),
    "hierarchical_bayesian": ModelSpec(
        "src.models.hierarchical_bayesian_model:HierarchicalBayesianModel",
        "pymc",
    ),
    "hierarchical_bayesian_regressor": ModelSpec(
        "src.models.hierarchical_bayesian_regressor:HierarchicalBayesianRegressor",
        "pymc",
    ),
    "hybrid_tabnet_bhm_fttransformer": ModelSpec(
        "src.models.blended_hurdle_model:BlendedHurdleModel",
        "torch",
    ),
    "spike_uplift_hurdle": ModelSpec(
        "src.models.spike_uplift_hurdle_model:SpikeUpliftHurdleModel",
        "pytorch_tabnet",
    ),
    "company_week_lightgbm": ModelSpec(
        "src.models.company_week_lightgbm_model:CompanyWeekLightGBMModel",
        "lightgbm",
    ),
    "company_week_tabnet": ModelSpec(
        "src.models.company_week_neural_model:CompanyWeekNeuralCorrectionModel",
        "pytorch_tabnet",
    ),
    "company_week_fttransformer": ModelSpec(
        "src.models.company_week_neural_model:CompanyWeekNeuralCorrectionModel",
        "torch",
    ),
    "company_week_bhm": ModelSpec(
        "src.models.company_week_bayesian_model:CompanyWeekBayesianModel",
        "pymc",
    ),
    "company_week_adaptive_spike": ModelSpec(
        "src.models.company_week_adaptive_spike_model:CompanyWeekAdaptiveSpikeModel",
        "pytorch_tabnet",
    ),
    "company_week_oof_gate_lgb_tabnet": ModelSpec(
        "src.models.company_week_oof_gate_model:CompanyWeekOOFExpertGateModel",
        "pytorch_tabnet",
    ),
    "company_week_oof_gate_catboost_tabnet": ModelSpec(
        "src.models.company_week_oof_gate_model:CompanyWeekOOFExpertGateModel",
        "catboost",
    ),
    "company_week_oof_gate_lgb_fttransformer": ModelSpec(
        "src.models.company_week_oof_gate_model:CompanyWeekOOFExpertGateModel",
        "torch",
    ),
    "company_week_bottom_up": ModelSpec(
        "src.models.company_week_bottom_up_model:CompanyWeekBottomUpModel"
    ),
    "company_week_ewma_adaptive": ModelSpec(
        "src.models.company_week_bottom_up_model:CompanyWeekBottomUpModel"
    ),
    "company_week_kalman_adaptive": ModelSpec(
        "src.models.company_week_bottom_up_model:CompanyWeekBottomUpModel"
    ),
    "company_week_dynamic_ensemble": ModelSpec(
        "src.models.company_week_dynamic_ensemble_model:CompanyWeekDynamicEnsembleModel"
    ),
    "deepar": ModelSpec(
        None, "pytorch_forecasting", False, "sequence adapter required"
    ),
    "tft": ModelSpec(None, "pytorch_forecasting", False, "sequence adapter required"),
    "informer": ModelSpec(None, None, False, "sequence adapter required"),
}


def register_model(name: str, import_path: str, dependency: str | None = None) -> None:
    """Register a project-specific adapter without changing the trainer."""

    MODEL_REGISTRY[name.lower()] = ModelSpec(import_path, dependency)


def create_model(name: str, config: Mapping[str, Any] | None = None) -> BaseModel:
    normalized_name = name.lower()
    if normalized_name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Registered models: {sorted(MODEL_REGISTRY)}"
        )
    spec = MODEL_REGISTRY[normalized_name]
    if not spec.implemented or spec.import_path is None:
        raise NotImplementedError(
            f"Model '{name}' is reserved in the registry but is not runnable: {spec.note}"
        )
    if spec.dependency and util.find_spec(spec.dependency) is None:
        raise ImportError(
            f"Model '{name}' requires optional package '{spec.dependency}'."
        )

    module_name, class_name = spec.import_path.split(":", maxsplit=1)
    model_class = getattr(import_module(module_name), class_name)
    model = model_class(config=config)
    if not isinstance(model, BaseModel):
        raise TypeError(f"Registered adapter {spec.import_path} must inherit BaseModel")
    return model


def model_status() -> list[dict[str, Any]]:
    return [
        {
            "model": name,
            "implemented": spec.implemented,
            "dependency": spec.dependency,
            "available": spec.available,
            "note": spec.note,
        }
        for name, spec in MODEL_REGISTRY.items()
    ]
