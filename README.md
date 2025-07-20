<div align="center">

# alignecho

**Cross-modal audio-text alignment & retrieval, in one small toolkit.**

Contrastive two-tower encoders · InfoNCE training · DTW forced alignment · retrieval benchmark

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-0a9edc.svg)](tests/)
[![Style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Version](https://img.shields.io/badge/version-0.6.0-informational.svg)](#changelog)

</div>

---

## Overview

**alignecho** encodes audio (log-mel or self-supervised features) and text
(transformer embeddings) into a shared space, trains them to agree with a
CLIP-style contrastive objective, and then lets you:

- **Retrieve** captions from audio and audio from captions, with the standard
  Recall@k / median-rank metrics.
- **Forced-align** an utterance to its transcript by walking a monotonic DTW
  path over the cross-modal similarity matrix, recovering rough token
  time-stamps.
- **Benchmark** a checkpoint over a manifest with a single command and get a
  tidy results table back.

The numpy-only pieces (`alignecho.align`, `alignecho.retrieval`) import without
torch, so you can drop the DTW aligner or the retrieval metrics into an existing
pipeline with almost no dependency cost.

## Architecture

```
        audio (log-mel / SSL frames)            text ("a dog barks twice")
                    │                                       │
        ┌───────────▼───────────┐               ┌───────────▼───────────┐
        │  ConvSubsampler (4x)   │               │  HF transformer        │
        │  Transformer encoder   │               │  (DistilBERT, ...)     │
        │  masked mean-pool      │               │  mean / CLS pool       │
        └───────────┬───────────┘               └───────────┬───────────┘
                    │  proj → R^d                            │  proj → R^d
                    ▼                                        ▼
              L2-normalise  ──────►  cosine sim  ◄──────  L2-normalise
                                        │
                          ┌─────────────┴──────────────┐
                          │  τ · (A · Tᵀ)  → InfoNCE    │   (training)
                          │  DTW over (1 − S)           │   (alignment)
                          │  argsort ranks → R@k, MedR  │   (retrieval)
                          └────────────────────────────┘
```

Both towers project to the same dimension `d` (default 256). A learnable
temperature τ (parameterised in log-space, à la CLIP) scales the logits.

## Installation

```bash
git clone https://github.com/ella-brown629/alignecho.git
cd alignecho
pip install -e ".[dev]"
```

Or just the runtime dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train

```bash
alignecho train --config configs/base.yaml --output-dir runs/exp1
```

The training loop does AdamW + linear-warmup-cosine decay, gradient clipping,
and per-epoch validation by global (not in-batch) retrieval `rsum`, saving the
best checkpoint to `runs/exp1/best.pt`.

### Benchmark

```bash
alignecho bench --manifest examples/toy_manifest.tsv \
    --checkpoint runs/exp1/best.pt --output-dir bench_out
```

Writes `bench_out/report.json` and `bench_out/report.csv`, and prints the
results table to stdout.

### Forced alignment

```bash
alignecho align --audio frames.npy --text tokens.npy --band 12 --hop 0.02
```

### Python API

```python
import numpy as np
from alignecho import cosine_sim_matrix, dtw_align, evaluate_bidirectional

# forced alignment over a similarity matrix
sim = cosine_sim_matrix(audio_frames, text_tokens)   # (T_a, T_t)
result = dtw_align(sim, band=12)
print(result.cost, result.to_frame_token_map())

# bidirectional retrieval metrics
a2t, t2a = evaluate_bidirectional(audio_emb, text_emb, ks=(1, 5, 10))
print(a2t.as_row())
```

Two runnable demos live under `examples/`:

```bash
python examples/align_demo.py
python examples/retrieval_demo.py
```
