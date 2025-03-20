import os

import pytest
import torch

from alignecho.data import (Collator, LogMelExtractor, PairItem, read_manifest)


def _write_manifest(tmp_path, rows, ext="tsv"):
    delim = "\t" if ext == "tsv" else ","
    path = os.path.join(tmp_path, f"m.{ext}")
    header = delim.join(["id", "audio_path", "text", "duration"])
    lines = [header]
    for r in rows:
        lines.append(delim.join(r))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def test_read_manifest_tsv(tmp_path):
    path = _write_manifest(tmp_path, [
        ["0", "a.wav", "a dog barks", "1.2"],
        ["1", "b.wav", "rain on a roof", "2.0"],
    ])
    items = read_manifest(path)
    assert len(items) == 2
    assert isinstance(items[0], PairItem)
    assert items[0].audio_path == "a.wav"
    assert items[1].duration == 2.0


def test_read_manifest_skips_incomplete_rows(tmp_path):
    path = _write_manifest(tmp_path, [
        ["0", "a.wav", "ok", "1.0"],
        ["1", "", "missing audio", "1.0"],
        ["2", "c.wav", "", "1.0"],
    ])
    items = read_manifest(path)
    assert len(items) == 1


def test_read_manifest_missing_columns(tmp_path):
    path = os.path.join(tmp_path, "bad.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("foo,bar\n1,2\n")
    with pytest.raises(ValueError):
        read_manifest(path)


def test_logmel_extractor_synthetic_is_deterministic():
    ext = LogMelExtractor(n_mels=40)
    f1 = ext("/nonexistent/clip.wav")
    f2 = ext("/nonexistent/clip.wav")
    assert f1.shape[1] == 40
    assert torch.allclose(f1, f2)


def test_collator_pads_audio_without_tokenizer():
    batch = [
        {"uid": "0", "audio_feats": torch.randn(10, 8), "audio_length": 10,
         "text": "x"},
        {"uid": "1", "audio_feats": torch.randn(4, 8), "audio_length": 4,
         "text": "y"},
    ]
    out = Collator(tokenizer=None)(batch)
    assert out["audio_feats"].shape == (2, 10, 8)
    assert out["audio_lengths"].tolist() == [10, 4]
    # the short clip's tail should be zero-padded
    assert torch.count_nonzero(out["audio_feats"][1, 4:]) == 0
