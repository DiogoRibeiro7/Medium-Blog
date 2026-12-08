"""Classical, matched kernel-transport and trained neural candidate generators."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable
import warnings
import numpy as np
from scipy.spatial.distance import pdist
from data import Array, Case, DESIGN, check_sample, simulate
from flow import Lift, Step, energy, geometry, moments

Sampler = Callable[[np.random.Generator, int], Array]


class CandidateFailure(RuntimeError):
    """Expected convergence or numerical failure, reported in the inventory."""


@dataclass
class Work:
    """Actual work counts, including failed attempts (not operation equivalents)."""
    fields: int = 0
    attempts: int = 0
    accepted: int = 0
    backtracks: int = 0
    objective_checks: int = 0
    em_iterations_selected_init: int = 0
    epochs: int = 0
    batches: int = 0


@dataclass(frozen=True)
class Generator:
    """A fitted, replayable sampler and estimated bytes of its numeric state."""
    sample: Sampler
    state_bytes: int
    parameters: int


def gaussian(train: Array) -> tuple[Array, Array]:
    return moments(train, DESIGN["gaussian_ridge"])


def gaussian_generator(train: Array, steps: tuple[Step, ...] = ()) -> Generator:
    """Replay stored fields on fresh independent source draws."""
    m, s = gaussian(train)
    def sample(rng: np.random.Generator, n: int) -> Array:
        x = rng.multivariate_normal(m, s, n)
        for step in steps:
            x = step.apply(x)
        return x
    size = m.nbytes+s.nbytes+sum(
        z.landmarks.nbytes+z.a.nbytes+z.c.nbytes+16 for z in steps)
    return Generator(sample, size, size//8)


def fit_flow(case: Case, train: Array, candidate: str, tier: str,
             mean_only: bool, work: Work) -> Generator:
    """Full and means-only paths share source, widths, landmarks and budgets."""
    if candidate == "zero":
        return gaussian_generator(train)
    m, s = gaussian(train)
    x = case.rng(100).multivariate_normal(m, s, DESIGN["fit_particles"])
    landmark_rng = case.rng(101)
    scale = float(np.median(pdist(train)))
    steps: list[Step] = []
    for _ in range(DESIGN["tiers"][tier]["flow_attempts"]):
        work.attempts += 1
        landmarks = train[landmark_rng.choice(len(train), DESIGN["rank"], replace=False)]
        widths = DESIGN["flow_widths"] if candidate == "guarded" else [float(candidate.split("=")[1])]
        choices = []
        for width in widths:
            work.fields += 1
            lift = Lift.build(train, landmarks, scale*width, DESIGN["ridge"])
            field = lift.field(x, mean_only)
            choices.append((width, lift, field, geometry(field, x)))
        if candidate == "guarded":
            limit = DESIGN["guard_fraction"]*max(c[3].desired for c in choices)
            choices = [c for c in choices if c[3].desired >= limit]
        _, lift, field, _ = max(choices, key=lambda c: (c[3].ratio, -c[0]))
        before = lift.objective(x, mean_only)
        work.objective_checks += 1
        velocity, tau = field.velocity(x), 1.
        for _ in range(DESIGN["backtracking_trials"]):
            trial = x+tau*velocity
            work.objective_checks += 1
            if np.isfinite(trial).all() and lift.objective(trial, mean_only) <= before+1e-12:
                x = trial
                steps.append(replace(field, tau=tau))
                work.accepted += 1
                break
            work.backtracks += 1
            tau *= .5
    return gaussian_generator(train, tuple(steps))


def fit_vae(case: Case, train: Array, candidate: str, tier: str, work: Work) -> Generator:
    """Train a diagonal Gaussian beta-VAE; sample the decoder likelihood."""
    import torch
    from torch import nn
    cfg = DESIGN["neural"]
    width_s, beta_s = candidate.split(";")
    width, beta = int(width_s.split("=")[1]), float(beta_s.split("=")[1])
    d, latent = case.d, min(case.d, cfg["latent_max"])
    lower, upper = cfg["log_variance_bounds"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(case.rng(200).integers(0, 2**31-1)))

    class VAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, 2*latent))
            self.decoder = nn.Sequential(nn.Linear(latent, width), nn.Tanh(), nn.Linear(width, 2*d))

        def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mean, lv = self.encoder(x).chunk(2, dim=-1)
            return mean, lv.clamp(lower, upper)

        def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mean, lv = self.decoder(z).chunk(2, dim=-1)
            return mean, lv.clamp(lower, upper)

    net = VAE().double()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    data = torch.from_numpy(train)
    for _ in range(DESIGN["tiers"][tier]["vae_epochs"]):
        work.epochs += 1
        for ids in torch.randperm(len(data)).split(cfg["batch_size"]):
            work.batches += 1
            x = data[ids]
            m, lv = net.encode(x)
            z = m+torch.exp(lv/2)*torch.randn_like(m)
            mu, logvar = net.decode(z)
            nll = .5*((x-mu).square()*torch.exp(-logvar)+logvar).sum(dim=1)
            kl = .5*(m.square()+lv.exp()-1-lv).sum(dim=1)
            loss = (nll+beta*kl).mean()
            if not torch.isfinite(loss):
                raise CandidateFailure("Nonfinite VAE training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    def sample(rng: np.random.Generator, n: int) -> Array:
        with torch.no_grad():
            z = torch.from_numpy(rng.normal(size=(n, latent)))
            eps = torch.from_numpy(rng.normal(size=(n, d)))
            mu, lv = net.decode(z)
            return (mu+torch.exp(lv/2)*eps).cpu().numpy()

    # Release needs only the decoder. Report total trained parameters separately.
    params = sum(p.numel() for p in net.parameters())
    decoder_bytes = sum(p.numel()*p.element_size() for p in net.decoder.parameters())
    return Generator(sample, decoder_bytes, params)


def fit_candidate(case: Case, train: Array, mu: Array, sd: Array, family: str,
                  candidate: str, tier: str, work: Work) -> Generator:
    """Fit on training only. No test or validation arrays enter this function."""
    if family in ("LGT", "Mean-only"):
        return fit_flow(case, train, candidate, tier, family == "Mean-only", work)
    if family == "Gaussian":
        return gaussian_generator(train)
    if family == "Oracle":
        return Generator(lambda rng, n: (simulate(case.law, rng, n, case.d)-mu)/sd,
                         mu.nbytes+sd.nbytes, 0)
    if family in ("Bootstrap", "KDE"):
        h = float(candidate.split("=")[1]) if family == "KDE" else 0.
        def sample(rng: np.random.Generator, n: int) -> Array:
            x = train[rng.integers(len(train), size=n)]
            return x+h*rng.normal(size=x.shape) if h else x.copy()
        return Generator(sample, train.nbytes+(8 if h else 0), 0)
    if family == "GMM":
        from sklearn.mixture import GaussianMixture
        from sklearn.exceptions import ConvergenceWarning
        cfg = DESIGN["gmm"]
        k = int(candidate.split("=")[1])
        model = GaussianMixture(n_components=k, covariance_type=cfg["covariance_type"],
                                reg_covar=cfg["reg_covar"], n_init=cfg["n_init"],
                                max_iter=DESIGN["tiers"][tier]["gmm_iterations"],
                                random_state=int(case.rng(300).integers(0, 2**31-1)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(train)
        work.em_iterations_selected_init = int(model.n_iter_)
        if cfg["require_convergence"] and not model.converged_:
            raise CandidateFailure("GMM selected initialisation did not converge")
        weights, means, covariances = model.weights_, model.means_, model.covariances_

        def sample(rng: np.random.Generator, n: int) -> Array:
            ids = rng.choice(k, n, p=weights)
            out = np.empty((n, case.d), dtype=np.float64)
            for i, (m, s) in enumerate(zip(means, covariances)):
                mask = ids == i
                out[mask] = rng.multivariate_normal(m, s, int(mask.sum()))
            return out
        size = weights.nbytes+means.nbytes+covariances.nbytes
        return Generator(sample, size, size//8)
    if family == "VAE":
        return fit_vae(case, train, candidate, tier, work)
    raise ValueError(f"Unknown family: {family}")


def release_key(family: str, phase: int) -> int:
    """Share probe/release streams for the Gaussian and matched flow families."""
    group = "Gaussian" if family in ("Gaussian", "Mean-only", "LGT") else family
    return 1000+100*DESIGN["families"].index(group)+phase


def validation_score(case: Case, val: Array, family: str, generator: Generator) -> float:
    """Common within-family probe noise; only this score chooses candidates."""
    n = DESIGN["probe_n"]
    probe = check_sample(generator.sample(case.rng(release_key(family, 1)), n), n, case.d)
    score = energy(probe, val)
    if not np.isfinite(score):
        raise FloatingPointError("Nonfinite validation energy")
    return score
