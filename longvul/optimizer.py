"""RGCL optimization and epoch-boundary checkpointing."""
import math
from pathlib import Path
import random

import numpy as np
import torch


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_training_state(run, model, optimizer, metadata, loop, *, scheduler=None):
    """Only called at optimizer boundaries; an interrupted write keeps last.pt intact."""
    run = Path(run)
    log = run / "best.training.jsonl"
    checkpoint = dict(
        config={
            k: v for k, v in metadata.items()
            if k not in ("environment", "checkpoint_interval")
        },
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        loop=loop,
        rng=rng_state(),
        log_position=log.stat().st_size if log.exists() else 0,
    )
    temporary = run / "last.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(run / "last.pt")


def load_training_state(run, model, optimizer, metadata, *, scheduler=None):
    run = Path(run)
    cp = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    expected = {
        k: v for k, v in metadata.items()
        if k not in ("environment", "checkpoint_interval")
    }
    if cp["config"] != expected:
        raise ValueError(f"{run}: resume configuration or data members differ")
    model.load_state_dict(cp["model"])
    optimizer.load_state_dict(cp["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(cp["scheduler"])
    # Work after the last committed optimizer step will be replayed, including
    # validation and candidate selection. Discard its incomplete/duplicate logs.
    log = run / "best.training.jsonl"
    position = cp["log_position"]
    if position and (not log.exists() or log.stat().st_size < position):
        raise ValueError(f"{log}: training history is shorter than the checkpoint")
    if log.exists():
        with log.open("r+b") as stream:
            stream.truncate(position)
    return cp["loop"], cp["rng"]


class AdamW(torch.optim.Optimizer):
    """The Transformers 4.19 AdamW rule, including epsilon before bias correction."""

    def __init__(self, params, lr=2e-5, eps=1e-8, weight_decay=0.0):
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight decay must be finite and nonnegative")
        super().__init__(params, dict(lr=lr, eps=eps, betas=(0.9, 0.999), weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("sparse gradients are not supported")
                state = self.state[p]
                if not state:
                    state.update(
                        step=0,
                        exp_avg=torch.zeros_like(p),
                        exp_avg_sq=torch.zeros_like(p),
                    )
                state["step"] += 1
                b1, b2 = group["betas"]
                g = p.grad
                avg, sq = state["exp_avg"], state["exp_avg_sq"]
                avg.mul_(b1).add_(g, alpha=1 - b1)
                sq.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = sq.sqrt().add_(group["eps"])
                step_size = (
                    group["lr"]
                    * math.sqrt(1 - b2 ** state["step"])
                    / (1 - b1 ** state["step"])
                )
                p.addcdiv_(avg, denom, value=-step_size)
                # Original Transformers AdamW applies decoupled decay AFTER its
                # adaptive update. The decay never enters either moment.
                decay = group.get("weight_decay", 0.0)
                if decay:
                    p.add_(p, alpha=-group["lr"] * decay)
        return loss
