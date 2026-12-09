"""Consistent experiment directories and a cumulative leaderboard."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class ExperimentStore:
    def __init__(
        self,
        output_root,
        experiment_name,
        run_name,
        leaderboard_filename="leaderboard.csv",
    ):
        self.output_root = Path(output_root)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        safe_run_name = str(run_name).replace(" ", "_")
        self.experiment_id = f"{timestamp}_{safe_run_name}"
        self.run_root = (
            self.output_root / "experiments" / str(experiment_name) / self.experiment_id
        )
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.leaderboard_filename = str(leaderboard_filename)

    def model_dir(self, model_name):
        path = self.run_root / str(model_name).lower()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def update_leaderboard(self, rows: list[dict]) -> Path:
        leaderboard_path = self.output_root / self.leaderboard_filename
        new_rows = pd.DataFrame(rows)
        if leaderboard_path.exists():
            existing = pd.read_csv(leaderboard_path)
            combined = pd.concat([existing, new_rows], ignore_index=True)
        else:
            combined = new_rows
        if {"experiment_id", "model"}.issubset(combined.columns):
            combined = combined.drop_duplicates(["experiment_id", "model"], keep="last")
        sort_column = "validation_wmape" if "validation_wmape" in combined else None
        if sort_column:
            combined = combined.sort_values(sort_column, na_position="last")
        leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(leaderboard_path, index=False)
        return leaderboard_path
