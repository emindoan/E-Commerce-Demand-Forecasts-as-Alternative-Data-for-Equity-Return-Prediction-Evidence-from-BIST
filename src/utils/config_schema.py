from dataclasses import dataclass, field


@dataclass
class TimeCVConfig:
    n_splits: int = 4
    validation_weeks: int = 13
    step_weeks: int = 13
    gap_weeks: int = 1
    min_train_weeks: int = 52
    max_train_weeks: int | None = None


@dataclass
class ExperimentConfig:
    experiment_name: str
    run_name: str
    models: list[str] = field(default_factory=lambda: ["naive"])
    random_seed: int = 42
    optuna: bool = True
    mlflow: bool = True
    save_fold_models: bool = True
    save_predictions: bool = True
    save_plots: bool = True
    evaluate_test: bool = False
    cv: TimeCVConfig = field(default_factory=TimeCVConfig)
