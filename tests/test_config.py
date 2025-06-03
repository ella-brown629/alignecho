import os

import pytest

from alignecho.config import (TrainConfig, load_train_config)


def _write(tmp_path, text):
    path = os.path.join(tmp_path, "cfg.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def test_defaults_round_trip(tmp_path):
    path = _write(tmp_path, "batch_size: 32\nepochs: 3\n")
    cfg = load_train_config(path)
    assert isinstance(cfg, TrainConfig)
    assert cfg.batch_size == 32
    assert cfg.epochs == 3
    # untouched nested defaults still present
    assert cfg.audio.proj_dim == cfg.text.proj_dim == 256


def test_nested_override(tmp_path):
    path = _write(tmp_path, """
batch_size: 16
audio:
  hidden: 128
  num_layers: 2
loss:
  name: hybrid
  alpha: 0.5
""")
    cfg = load_train_config(path)
    assert cfg.audio.hidden == 128
    assert cfg.audio.num_layers == 2
    assert cfg.loss.name == "hybrid"
    assert cfg.loss.alpha == 0.5


def test_unknown_key_raises(tmp_path):
    path = _write(tmp_path, "not_a_real_key: 1\n")
    with pytest.raises(KeyError):
        load_train_config(path)
