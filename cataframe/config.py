"""Configuration loading without embedded local paths or credentials."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    model_path: Path
    data_root: Path
    work_root: Path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        data: dict = {}
        if path is not None:
            config_path = Path(path).expanduser()
            if not config_path.is_file():
                raise FileNotFoundError(f"config file not found: {config_path}")
            data = json.loads(config_path.read_text(encoding="utf-8"))

        model = os.environ.get("CATAFRAME_MODEL_PATH", data.get("model_path", ""))
        data_root = os.environ.get("CATAFRAME_DATA_ROOT", data.get("data_root", ""))
        work_root = os.environ.get("CATAFRAME_WORK_ROOT", data.get("work_root", ""))
        if not model:
            raise ValueError("model_path is required in config or CATAFRAME_MODEL_PATH")
        if not data_root:
            raise ValueError("data_root is required in config or CATAFRAME_DATA_ROOT")
        if not work_root:
            raise ValueError("work_root is required in config or CATAFRAME_WORK_ROOT")
        return cls(Path(model).expanduser(), Path(data_root).expanduser(), Path(work_root).expanduser())
