"""Neural spline flow and DDPM candidates for the Phase C neural extension.

Both families are trained on standardised training rows only, on one CPU
thread, with deterministic PyTorch algorithms. Sampling draws all randomness
from the NumPy generator passed by the runner, so a release is replayable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

Array = np.ndarray


@dataclass
class NeuralWork:
    """Actual optimisation work, recorded for every candidate."""
    steps: int = 0
    examples: int = 0


def parse(candidate: str) -> dict[str, int]:
    """'layers=4;width=32' -> {'layers': 4, 'width': 32}."""
    return {k: int(v) for k, v in (item.split("=") for item in candidate.split(";"))}


def torch_setup(seed: int) -> torch.Generator:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def cosine_lr(step: int, total: int, base: float) -> float:
    return base*.5*(1+math.cos(math.pi*step/total))


# ----------------------------------------------------------------------------
# Rational-quadratic spline coupling flow (Durkan, Bekasov, Murray, Papamakarios 2019)
# ----------------------------------------------------------------------------

MIN_BIN = 1e-3
MIN_DERIV = 1e-3
DERIV_SHIFT = math.log(math.expm1(1-MIN_DERIV))  # softplus(0+shift)+MIN_DERIV = 1


def _knots(raw: torch.Tensor, bound: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Unnormalised bin parameters -> knot positions and bin sizes on [-B, B]."""
    k = raw.shape[-1]
    size = MIN_BIN+(1-MIN_BIN*k)*torch.softmax(raw, dim=-1)
    cum = F.pad(torch.cumsum(size, dim=-1), (1, 0), value=0.)
    cum = 2*bound*cum-bound
    cum = torch.cat([torch.full_like(cum[..., :1], -bound), cum[..., 1:-1],
                     torch.full_like(cum[..., :1], bound)], dim=-1)
    return cum, cum[..., 1:]-cum[..., :-1]


def rq_spline(x: torch.Tensor, w: torch.Tensor, h: torch.Tensor, d: torch.Tensor,
              bound: float, inverse: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Monotone rational-quadratic spline on [-B, B], identity outside.

    x has shape (n, m); w and h have shape (n, m, K); d has shape (n, m, K-1).
    Returns the transformed values and log|dy/dx| (forward) or log|dx/dy| (inverse).
    The spline is evaluated on clamped inputs everywhere and replaced by the
    identity outside the interval, which keeps tensor shapes fixed.
    """
    inside = (x >= -bound) & (x <= bound)
    xi = x.clamp(-bound, bound)
    cw, bw = _knots(w, bound)
    ch, bh = _knots(h, bound)
    deriv = MIN_DERIV+F.softplus(d+DERIV_SHIFT)
    ones = torch.ones_like(deriv[..., :1])
    deriv = torch.cat([ones, deriv, ones], dim=-1)
    grid = ch if inverse else cw
    idx = torch.searchsorted(grid[..., 1:-1].contiguous(), xi[..., None].contiguous()).clamp(0, w.shape[-1]-1)
    take = lambda t: t.gather(-1, idx)[..., 0]
    x_k, w_k, y_k, h_k = take(cw), take(bw), take(ch), take(bh)
    d_k, d_k1 = take(deriv[..., :-1]), take(deriv[..., 1:])
    s_k = h_k/w_k
    if inverse:
        dy = xi-y_k
        a = h_k*(s_k-d_k)+dy*(d_k1+d_k-2*s_k)
        b = h_k*d_k-dy*(d_k1+d_k-2*s_k)
        c = -s_k*dy
        disc = (b*b-4*a*c).clamp_min(0.)
        theta = (2*c)/(-b-torch.sqrt(disc))
        value = theta*w_k+x_k
    else:
        theta = (xi-x_k)/w_k
    one_m = theta*(1-theta)
    denom = s_k+(d_k1+d_k-2*s_k)*one_m
    if not inverse:
        value = y_k+h_k*(s_k*theta*theta+d_k*one_m)/denom
    num = s_k*s_k*(d_k1*theta*theta+2*s_k*one_m+d_k*(1-theta)**2)
    ld = torch.log(num)-2*torch.log(denom)
    out = torch.where(inside, value, x)
    logdet = torch.where(inside, -ld if inverse else ld, torch.zeros_like(x))
    return out, logdet


class Coupling(nn.Module):
    """Transform the masked-out coordinates conditional on the others."""

    def __init__(self, mask: torch.Tensor, width: int, bins: int, bound: float) -> None:
        super().__init__()
        self.register_buffer("cond_idx", torch.nonzero(mask)[:, 0])
        self.register_buffer("move_idx", torch.nonzero(~mask)[:, 0])
        self.bins, self.bound = bins, bound
        n_in, self.n_out = len(self.cond_idx), len(self.move_idx)
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, self.n_out*(3*bins-1)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, inverse: bool) -> tuple[torch.Tensor, torch.Tensor]:
        cond, moving = x[:, self.cond_idx], x[:, self.move_idx]
        p = self.net(cond).view(len(x), self.n_out, 3*self.bins-1)
        w, h, d = p[..., :self.bins], p[..., self.bins:2*self.bins], p[..., 2*self.bins:]
        y, ld = rq_spline(moving, w, h, d, self.bound, inverse)
        out = torch.cat([cond, y], dim=1)[:, torch.argsort(torch.cat([self.cond_idx, self.move_idx]))]
        return out, ld.sum(dim=1)


class SplineFlow(nn.Module):
    """Gaussian base, alternating masks, fixed permutations between couplings."""

    def __init__(self, d: int, layers: int, width: int, bins: int, bound: float, rng: np.random.Generator) -> None:
        super().__init__()
        self.d = d
        half = np.arange(d) < d//2
        self.layers = nn.ModuleList()
        perms = []
        for i in range(layers):
            mask = torch.from_numpy(half if i % 2 == 0 else ~half)
            self.layers.append(Coupling(mask, width, bins, bound))
            perms.append(rng.permutation(d) if d > 2 else np.arange(d))
        self.register_buffer("perms", torch.from_numpy(np.stack(perms)))
        self.register_buffer("inverse_perms", torch.from_numpy(np.stack([np.argsort(p) for p in perms])))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(len(x), dtype=x.dtype)
        for layer, perm in zip(self.layers, self.perms):
            x = x[:, perm]
            x, ld = layer(x, inverse=False)
            total = total+ld
        base = -.5*(x*x).sum(dim=1)-.5*self.d*math.log(2*math.pi)
        return base+total

    @torch.no_grad()
    def sample_from(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for layer, inv in zip(reversed(self.layers), reversed(self.inverse_perms)):
            x, _ = layer(x, inverse=True)
            x = x[:, inv]
        return x


# ----------------------------------------------------------------------------
# Denoising diffusion probabilistic model (Ho, Jain, Abbeel 2020), cosine schedule
# ----------------------------------------------------------------------------

def cosine_schedule(steps: int, s: float = .008) -> tuple[np.ndarray, np.ndarray]:
    """Nichol and Dhariwal (2021) cumulative schedule; betas clipped at 0.999."""
    t = np.arange(steps+1)/steps
    f = np.cos((t+s)/(1+s)*np.pi/2)**2
    alpha_bar = f/f[0]
    betas = np.clip(1-alpha_bar[1:]/alpha_bar[:-1], 0, .999)
    return betas, np.cumprod(1-betas)


class EpsNet(nn.Module):
    """MLP noise predictor with a sinusoidal time embedding."""

    def __init__(self, d: int, width: int, steps: int, embed: int = 32) -> None:
        super().__init__()
        self.steps, self.embed = steps, embed
        self.net = nn.Sequential(nn.Linear(d+embed, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, d))

    def time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed//2
        freq = torch.exp(-math.log(1000.)*torch.arange(half, dtype=torch.float32)/half)
        arg = (t.float()/self.steps)[:, None]*freq[None, :]*1000.
        return torch.cat([torch.sin(arg), torch.cos(arg)], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, self.time_embedding(t)], dim=1))


# ----------------------------------------------------------------------------
# Training and replayable samplers
# ----------------------------------------------------------------------------

def _batches(n: int, batch: int, gen: torch.Generator):
    while True:
        order = torch.randperm(n, generator=gen)
        for start in range(0, n-batch+1 if n >= batch else 1, batch):
            yield order[start:start+batch]


def train_flow(train: Array, candidate: str, cfg: dict[str, Any], steps: int, seed: int,
               rng_perm: np.random.Generator, work: NeuralWork):
    """Maximum likelihood with Adam, cosine learning-rate decay and clipping."""
    gen = torch_setup(seed)
    p = parse(candidate)
    d = train.shape[1]
    model = SplineFlow(d, p["layers"], p["width"], cfg["bins"], cfg["tail_bound"], rng_perm)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    data = torch.from_numpy(train.astype(np.float32))
    batch = min(cfg["batch_size"], len(train))
    it = _batches(len(train), batch, gen)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = cosine_lr(step, steps, cfg["learning_rate"])
        x = data[next(it)]
        loss = -model.log_prob(x).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite flow training loss")
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"])
        opt.step()
        work.steps += 1
        work.examples += len(x)
    model.eval()

    def sample(rng: np.random.Generator, n: int) -> Array:
        z = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
        return model.sample_from(z).double().numpy()

    params = sum(q.numel() for q in model.parameters())
    size = sum(q.numel()*q.element_size() for q in model.parameters())
    size += sum(b.numel()*b.element_size() for b in model.buffers())
    return sample, size, params


def train_diffusion(train: Array, candidate: str, cfg: dict[str, Any], steps: int, seed: int,
                    work: NeuralWork):
    """Epsilon-prediction DDPM, cosine schedule, ancestral sampling with posterior variance."""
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
    alpha_prev = np.r_[1., alpha_bar[:-1]]
    post_var = betas*(1-alpha_prev)/(1-alpha_bar)

    @torch.no_grad()
    def sample(rng: np.random.Generator, n: int) -> Array:
        x = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
        for k in reversed(range(horizon)):
            eps = model(x, torch.full((n,), k, dtype=torch.long))
            mean = (x-betas[k]/math.sqrt(1-alpha_bar[k])*eps)/math.sqrt(1-betas[k])
            if k > 0:
                noise = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
                x = mean+math.sqrt(post_var[k])*noise
            else:
                x = mean
        return x.double().numpy()

    params = sum(q.numel() for q in model.parameters())
    size = sum(q.numel()*q.element_size() for q in model.parameters())+8*2*horizon
    return sample, size, params
