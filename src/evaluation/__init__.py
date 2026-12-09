"""Evaluation package with lazy public imports."""

__all__ = ["Evaluator", "classification_metrics", "regression_metrics"]


def __getattr__(name):
    if name == "Evaluator":
        from src.evaluation.evaluator import Evaluator

        return Evaluator
    if name in {"classification_metrics", "regression_metrics"}:
        from src.evaluation.metrics import (
            classification_metrics,
            regression_metrics,
        )

        return {
            "classification_metrics": classification_metrics,
            "regression_metrics": regression_metrics,
        }[name]
    raise AttributeError(name)
