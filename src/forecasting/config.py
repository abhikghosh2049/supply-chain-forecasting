from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class Settings(BaseModel):
    base: dict[str, Any]
    model: dict[str, Any]
    inventory: dict[str, Any]

    @property
    def raw_dir(self) -> Path:
        return Path(self.base["data"]["raw_dir"])

    @property
    def processed_dir(self) -> Path:
        return Path(self.base["data"]["processed_dir"])

    @property
    def predictions_dir(self) -> Path:
        return Path(self.base["data"]["predictions_dir"])

    @property
    def monitoring_dir(self) -> Path:
        return Path(self.base["data"]["monitoring_dir"])


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_settings(config_dir: str | Path = "configs") -> Settings:
    cfg_path = Path(config_dir)
    return Settings(
        base=load_yaml(cfg_path / "base.yaml"),
        model=load_yaml(cfg_path / "model_lgbm.yaml"),
        inventory=load_yaml(cfg_path / "inventory.yaml"),
    )