"""Contrastive training loop for the two-tower alignment model.

Nothing fancy here -- a straightforward AdamW + linear-warmup-cosine schedule,
gradient clipping, periodic validation via in-batch retrieval, and checkpoint
saving keyed on the validation ``rsum``. The loop is intentionally readable
rather than maximally fast.
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import AudioTextDataset, build_collate
from .encoders import (AlignEchoModel, AudioEncoder, TextEncoder)
from .losses import HybridContrastiveLoss, InfoNCELoss, TripletMarginLoss
from .retrieval import aggregate_reports, evaluate_bidirectional


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_warmup_lambda(step: int, warmup: int, total: int) -> float:
    """LR multiplier: linear warmup then cosine decay to ~0."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, progress)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model(cfg: TrainConfig) -> AlignEchoModel:
    audio = AudioEncoder(cfg.audio)
    text = TextEncoder(cfg.text)
    return AlignEchoModel(audio, text)


def build_loss(cfg: TrainConfig):
    name = cfg.loss.name.lower()
    if name == "infonce":
        return InfoNCELoss(cfg.loss.label_smoothing)
    if name == "triplet":
        return TripletMarginLoss(cfg.loss.margin)
    if name == "hybrid":
        return HybridContrastiveLoss(cfg.loss.alpha, cfg.loss.margin,
                                     cfg.loss.label_smoothing)
    raise ValueError(f"unknown loss '{cfg.loss.name}'")


def _compute_loss(loss_fn, out: Dict) -> torch.Tensor:
    """Dispatch on the loss type, which needs different arguments."""
    if isinstance(loss_fn, InfoNCELoss):
        return loss_fn(out["logits"])
    if isinstance(loss_fn, TripletMarginLoss):
        return loss_fn(out["audio_emb"], out["text_emb"])
    if isinstance(loss_fn, HybridContrastiveLoss):
        return loss_fn(out["logits"], out["audio_emb"], out["text_emb"])
    raise TypeError(f"unsupported loss {type(loss_fn)!r}")


def move_batch(batch: Dict, device: torch.device) -> Dict:
    moved = {}
    for k, v in batch.items():
        moved[k] = v.to(device) if torch.is_tensor(v) else v
    return moved


@torch.no_grad()
def validate(model: AlignEchoModel, loader: DataLoader,
             device: torch.device) -> Dict[str, float]:
    """Gather embeddings over the val set and compute global retrieval metrics.

    We accumulate the *whole* validation set into memory and rank against it,
    which is the standard protocol for caption retrieval benchmarks (in-batch
    metrics during training are optimistic).
    """
    model.eval()
    audio_chunks = []
    text_chunks = []
    for batch in loader:
        batch = move_batch(batch, device)
        a = model.encode_audio(batch["audio_feats"], batch.get("audio_lengths"))
        t = model.encode_text(batch["input_ids"], batch.get("attention_mask"))
        audio_chunks.append(a.cpu().numpy())
        text_chunks.append(t.cpu().numpy())
    audio = np.concatenate(audio_chunks, axis=0)
    text = np.concatenate(text_chunks, axis=0)
    reports = evaluate_bidirectional(audio, text)
    summary = aggregate_reports(reports)
    return summary


def save_checkpoint(model: AlignEchoModel, path: str, meta: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, path)


def train(cfg: TrainConfig) -> Dict[str, float]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    collate = build_collate(cfg.text.model_name, cfg.text.max_length)
    train_ds = AudioTextDataset(cfg.train_manifest)
    val_ds = AudioTextDataset(cfg.val_manifest)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate)

    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)

    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay, betas=tuple(cfg.optim.betas),
    )
    total_steps = cfg.optim.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: cosine_warmup_lambda(s, cfg.optim.warmup_steps, total_steps)
    )

    best_rsum = -1.0
    step = 0
    best_summary: Dict[str, float] = {}
    for epoch in range(cfg.epochs):
        model.train()
        epoch_start = time.time()
        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model(batch)
            loss = _compute_loss(loss_fn, out)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optim.step()
            sched.step()
            model.clamp_logit_scale()

            if step % cfg.log_every == 0:
                lr = sched.get_last_lr()[0]
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} "
                      f"scale {out['scale'].item():.2f} lr {lr:.2e}")
            step += 1
            if step >= total_steps:
                break

        if (epoch + 1) % cfg.eval_every == 0:
            summary = validate(model, val_loader, device)
            print(f"[val] epoch {epoch} {summary}")
            if summary["rsum"] > best_rsum:
                best_rsum = summary["rsum"]
                best_summary = summary
                save_checkpoint(
                    model, os.path.join(cfg.output_dir, "best.pt"),
                    meta={"epoch": epoch, "summary": summary},
                )
        print(f"epoch {epoch} done in {time.time() - epoch_start:.1f}s")
        if step >= total_steps:
            break

    return best_summary
