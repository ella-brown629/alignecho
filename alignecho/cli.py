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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="alignecho",
        description="Cross-modal audio-text alignment & retrieval toolkit.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="train the two-tower contrastive model")
    pt.add_argument("--config", required=True, help="path to a training YAML")
    pt.add_argument("--output-dir", default=None)
    pt.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    pt.set_defaults(func=_cmd_train)

    pb = sub.add_parser("bench", help="benchmark retrieval on a manifest")
    pb.add_argument("--manifest", required=True)
    pb.add_argument("--checkpoint", default=None)
    pb.add_argument("--output-dir", default="bench_out")
    pb.add_argument("--text-model", default="distilbert-base-uncased")
    pb.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    pb.add_argument("--device", default="cpu")
    pb.set_defaults(func=_cmd_bench)

    pa = sub.add_parser("align", help="forced-align one audio-text pair")
    pa.add_argument("--audio", required=True, help=".npy of (T_a, D) frames")
    pa.add_argument("--text", required=True, help=".npy of (T_t, D) tokens")
    pa.add_argument("--band", type=int, default=None, help="Sakoe-Chiba radius")
    pa.add_argument("--hop", type=float, default=None,
                    help="audio frame hop in seconds, to emit time spans")
    pa.set_defaults(func=_cmd_align)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
