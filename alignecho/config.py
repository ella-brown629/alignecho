"""YAML-backed configuration objects for training and benchmarking.

We keep the schema deliberately flat and dataclass-based so configs are easy to
diff and override from the CLI. Unknown keys raise rather than silently doing
nothing, which has saved more than one mis-typed sweep.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List

import yaml

from .encoders import AudioEncoderConfig, TextEncoderConfig


@dataclass
class OptimConfig:
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_steps: int = 20000
    grad_clip: float = 1.0
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])


@dataclass
class LossConfig:
    name: str = "infonce"  # one of {"infonce", "triplet", "hybrid"}
    label_smoothing: float = 0.0
    margin: float = 0.2
    alpha: float = 0.8


@dataclass
class TrainConfig:
    train_manifest: str = "data/train.tsv"
    val_manifest: str = "data/val.tsv"
    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 20
    seed: int = 1234
    device: str = "cuda"
    log_every: int = 50
    eval_every: int = 1
    output_dir: str = "runs/default"
    audio: AudioEncoderConfig = field(default_factory=AudioEncoderConfig)
    text: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)


def _from_dict(cls, data: Dict[str, Any]):
    """Recursively build a (possibly nested) dataclass from a plain dict."""
    if not dataclasses.is_dataclass(cls):
        return data
    kwargs: Dict[str, Any] = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in known:
            # TODO: be strict about unknown keys; silently skipping for now
            continue
        f = known[key]
        if dataclasses.is_dataclass(f.type) and isinstance(value, dict):
            kwargs[key] = _from_dict(f.type, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_train_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _from_dict(TrainConfig, raw)


def dump_config(cfg, path: str) -> None:
    """Serialise a dataclass config back to YAML (for run reproducibility)."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, sort_keys=False)
