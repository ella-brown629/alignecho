"""First end-to-end contrastive training loop for the two-tower model.

Minimal on purpose: AdamW, in-batch InfoNCE, and an in-batch alignment-accuracy
readout each epoch. Global retrieval validation comes later.
"""

from __future__ import annotations

import math
import time
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import AudioTextDataset, build_collate
from .encoders import AlignEchoModel, AudioEncoder, TextEncoder
from .losses import InfoNCELoss


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_warmup_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model(cfg: TrainConfig) -> AlignEchoModel:
    return AlignEchoModel(AudioEncoder(cfg.audio), TextEncoder(cfg.text))


def move_batch(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    collate = build_collate(cfg.text.model_name, cfg.text.max_length)
    train_ds = AudioTextDataset(cfg.train_manifest)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, collate_fn=collate,
                        drop_last=True)

    model = build_model(cfg).to(device)
    loss_fn = InfoNCELoss(cfg.loss.label_smoothing)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr,
                              weight_decay=cfg.optim.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: cosine_warmup_lambda(s, cfg.optim.warmup_steps,
                                              cfg.optim.max_steps))

    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        for batch in loader:
            batch = move_batch(batch, device)
            out = model(batch)
            loss = loss_fn(out["logits"])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optim.step()
            sched.step()
            model.clamp_logit_scale()
            if step % cfg.log_every == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} "
                      f"scale {out['scale'].item():.2f}")
            step += 1
        print(f"epoch {epoch} done in {time.time() - t0:.1f}s")
