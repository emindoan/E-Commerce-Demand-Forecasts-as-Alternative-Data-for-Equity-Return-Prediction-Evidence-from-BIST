from pathlib import Path

import yaml


class ConfigLoader:
    @staticmethod
    def load(path):
        source = Path(path)
        with source.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict):
            raise TypeError(f"Configuration must be a YAML mapping: {source}")
        return config
