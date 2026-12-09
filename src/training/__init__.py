"""Training package with lazy public imports."""

__all__ = ["ExpandingWindowSplitter", "ExperimentRunner", "Trainer"]


def __getattr__(name):
    if name == "ExperimentRunner":
        from src.training.experiment_runner import ExperimentRunner

        return ExperimentRunner
    if name == "ExpandingWindowSplitter":
        from src.training.time_series_cv import ExpandingWindowSplitter

        return ExpandingWindowSplitter
    if name == "Trainer":
        from src.training.trainer import Trainer

        return Trainer
    raise AttributeError(name)
