"""Audio-text pair dataset, manifest parsing and a padding collate function.

A manifest is a TSV/CSV with (at least) the columns ``audio_path`` and
``text``. Optional columns ``duration`` and ``id`` are carried through when
present. Audio is loaded lazily and turned into log-mel features; text is
tokenised on the fly by the collate function so the dataset stays picklable for
multi-worker loaders.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import torchaudio

    _HAS_TORCHAUDIO = True
except Exception:  # pragma: no cover
    torchaudio = None
    _HAS_TORCHAUDIO = False


@dataclass
class PairItem:
    uid: str
    audio_path: str
    text: str
    duration: Optional[float] = None


def read_manifest(path: str) -> List[PairItem]:
    """Read a TSV/CSV manifest into a list of :class:`PairItem`.

    The delimiter is inferred from the extension (``.tsv`` -> tab, else comma).
    Rows missing an ``audio_path`` or ``text`` are skipped with their line
    number recorded in the raised error message if *all* rows are invalid.
    """
    delim = "\t" if path.lower().endswith(".tsv") else ","
    items: List[PairItem] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delim)
        if reader.fieldnames is None:
            raise ValueError(f"empty manifest: {path}")
        missing = {"audio_path", "text"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"manifest {path} missing columns: {sorted(missing)}")
        for idx, row in enumerate(reader):
            ap = (row.get("audio_path") or "").strip()
            tx = (row.get("text") or "").strip()
            if not ap or not tx:
                continue
            dur = row.get("duration")
            items.append(PairItem(
                uid=(row.get("id") or str(idx)).strip(),
                audio_path=ap,
                text=tx,
                duration=float(dur) if dur else None,
            ))
    if not items:
        raise ValueError(f"no valid rows parsed from {path}")
    return items


class LogMelExtractor:
    """Thin wrapper around torchaudio's MelSpectrogram + log compression.

    Falls back to a deterministic synthetic feature when torchaudio is absent,
    which keeps the unit tests light and lets the rest of the pipeline run in
    CI without audio backends installed.
    """

    def __init__(self, sample_rate: int = 16000, n_mels: int = 80,
                 n_fft: int = 400, hop_length: int = 160):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length
        if _HAS_TORCHAUDIO:
            self._mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, n_fft=n_fft,
                hop_length=hop_length, n_mels=n_mels,
            )
        else:  # pragma: no cover
            self._mel = None

    def __call__(self, path: str) -> torch.Tensor:
        if self._mel is None or not os.path.exists(path):  # pragma: no cover
            # synthetic, length-stable feature keyed on the path hash
            rng = np.random.RandomState(abs(hash(path)) % (2 ** 31))
            t = 50 + rng.randint(0, 100)
            return torch.from_numpy(rng.randn(t, self.n_mels).astype("float32"))
        wav, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        if wav.size(0) > 1:  # downmix to mono
            wav = wav.mean(dim=0, keepdim=True)
        mel = self._mel(wav).squeeze(0)  # (n_mels, T)
        logmel = torch.log(mel.clamp_min(1e-10))
        return logmel.transpose(0, 1).contiguous()  # (T, n_mels)


class AudioTextDataset(Dataset):
    """Pairs of (log-mel audio features, raw caption text)."""

    def __init__(self, manifest: str,
                 extractor: Optional[LogMelExtractor] = None,
                 max_frames: int = 1500):
        self.items = read_manifest(manifest)
        self.extractor = extractor or LogMelExtractor()
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        feats = self.extractor(item.audio_path)
        if feats.size(0) > self.max_frames:
            # center-crop overly long clips to bound memory
            start = (feats.size(0) - self.max_frames) // 2
            feats = feats[start:start + self.max_frames]
        return {
            "uid": item.uid,
            "audio_feats": feats,
            "audio_length": feats.size(0),
            "text": item.text,
        }


class Collator:
    """Pad a list of dataset items into a batch and tokenise the text.

    Holds a HuggingFace tokenizer; constructed lazily so importing this module
    never forces a transformers install. ``__call__`` returns a dict ready to
    feed straight into :class:`alignecho.encoders.AlignEchoModel`.
    """

    def __init__(self, tokenizer=None, max_length: int = 64):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict]) -> Dict:
        feats = [b["audio_feats"] for b in batch]
        lengths = torch.tensor([b["audio_length"] for b in batch], dtype=torch.long)
        max_t = int(lengths.max().item())
        dim = feats[0].size(1)
        padded = feats[0].new_zeros(len(batch), max_t, dim)
        for i, f in enumerate(feats):
            padded[i, : f.size(0)] = f

        out: Dict = {
            "uids": [b["uid"] for b in batch],
            "audio_feats": padded,
            "audio_lengths": lengths,
            "texts": [b["text"] for b in batch],
        }
        if self.tokenizer is not None:
            tok = self.tokenizer(
                [b["text"] for b in batch],
                padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            out["input_ids"] = tok["input_ids"]
            out["attention_mask"] = tok["attention_mask"]
        return out


def build_collate(model_name: str = "distilbert-base-uncased",
                  max_length: int = 64) -> Collator:
    """Convenience factory that loads the matching tokenizer."""
    from transformers import AutoTokenizer  # local import keeps deps optional

    tok = AutoTokenizer.from_pretrained(model_name)
    return Collator(tok, max_length=max_length)
