"""Revision C.1: Phase C DDPM training, unchanged, with a clipped clean-sample sampler."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural import EpsNet, _batches, cosine_lr, cosine_schedule, parse, torch_setup  # noqa: E402

Array = np.ndarray


def train_network(train: Array, candidate: str, cfg: dict[str, Any], steps: int, seed: int, work: Any):
    """The training loop of neural.train_diffusion, line for line, returning the network."""
    gen = torch_setup(seed)
    p = parse(candidate)
    d, horizon = train.shape[1], p["T"]
    betas, alpha_bar = cosine_schedule(horizon)
    ab = torch.from_numpy(alpha_bar.astype(np.float32))
    model = EpsNet(d, p["width"], horizon)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    data = torch.from_numpy(train.astype(np.float32))
    batch = min(cfg["batch_size"], len(train))
    it = _batches(len(train), batch, gen)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = cosine_lr(step, steps, cfg["learning_rate"])
        x0 = data[next(it)]
        t = torch.randint(0, horizon, (len(x0),), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        a = ab[t][:, None]
        loss = F.mse_loss(model(torch.sqrt(a)*x0+torch.sqrt(1-a)*eps, t), eps)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite diffusion training loss")
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"])
        opt.step()
        work.steps += 1
        work.examples += len(x0)
    model.eval()
    return model, betas, alpha_bar


def clipped_sampler(model: EpsNet, betas: np.ndarray, alpha_bar: np.ndarray, d: int, bound: float):
    """Posterior-mean sampler from a clipped clean-sample prediction (Ho et al. 2020)."""
    horizon = len(betas)
    alpha_prev = np.r_[1., alpha_bar[:-1]]
    post_var = betas*(1-alpha_prev)/(1-alpha_bar)
    coef_x0 = np.sqrt(alpha_prev)*betas/(1-alpha_bar)
    coef_xt = np.sqrt(1-betas)*(1-alpha_prev)/(1-alpha_bar)

    @torch.no_grad()
    def sample(rng: np.random.Generator, n: int) -> Array:
        x = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
        for k in reversed(range(horizon)):
            eps = model(x, torch.full((n,), k, dtype=torch.long))
            x0 = ((x-math.sqrt(1-alpha_bar[k])*eps)/math.sqrt(alpha_bar[k])).clamp(-bound, bound)
            if k > 0:
                noise = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
                x = float(coef_x0[k])*x0+float(coef_xt[k])*x+math.sqrt(post_var[k])*noise
            else:
                x = x0
        return x.double().numpy()
    return sample


def train_diffusion_clip(train: Array, candidate: str, cfg: dict[str, Any], steps: int, seed: int,
                         bound: float, work: Any):
    model, betas, alpha_bar = train_network(train, candidate, cfg, steps, seed, work)
    sample = clipped_sampler(model, betas, alpha_bar, train.shape[1], bound)
    params = sum(q.numel() for q in model.parameters())
    size = sum(q.numel()*q.element_size() for q in model.parameters())+8*2*len(betas)
    return sample, size, params
