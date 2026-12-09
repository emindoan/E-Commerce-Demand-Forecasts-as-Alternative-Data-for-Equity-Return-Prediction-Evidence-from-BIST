"""Backward-compatible factory facade around the lazy registry."""

from src.models.model_registry import create_model


class ModelFactory:
    @staticmethod
    def create(model_name, config=None):
        return create_model(model_name, config)
