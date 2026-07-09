"""Persistence utilities."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def save_model(obj: Any, path: str | Path) -> None:
    path = Path(path)
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_model(path: str | Path) -> Any:
    path = Path(path)
    with path.open("rb") as f:
        return pickle.load(f)
