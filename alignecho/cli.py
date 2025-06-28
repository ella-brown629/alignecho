"""Command-line entry point: ``alignecho train|bench|align``.

A single argparse front door over the three things you actually do with the
toolkit: train a model, benchmark a checkpoint on a manifest, and produce a
forced alignment for one audio-text pair.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np


def _cmd_train(args: argparse.Namespace) -> int:
    from .config import dump_config, load_train_config
    from .train import train

    cfg = load_train_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.device:
        cfg.device = args.device
    dump_config(cfg, f"{cfg.output_dir}/resolved_config.yaml")
    summary = train(cfg)
    print("best validation summary:", summary)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark

    run_benchmark(
        manifest=args.manifest,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        ks=tuple(args.ks),
        model_name=args.text_model,
        device=args.device,
    )
    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    """Forced-align one pair given pre-extracted .npy embedding files.

    Expects ``--audio`` and ``--text`` to point at ``(T, D)`` numpy arrays of
    per-frame / per-token embeddings. Prints the alignment cost and, optionally,
    token time spans.
    """
    from .align import cosine_sim_matrix, dtw_align, segment_boundaries

    audio = np.load(args.audio)
    text = np.load(args.text)
    sim = cosine_sim_matrix(audio, text)
    result = dtw_align(sim, band=args.band)
    print(f"alignment cost: {result.cost:.4f} over {len(result.path)} steps")
    if args.hop:
        spans = segment_boundaries(result, hop_seconds=args.hop)
        for tok, start, end in spans:
            print(f"  token {tok:>3d}  {start:7.3f} - {end:7.3f}s")
    return 0


