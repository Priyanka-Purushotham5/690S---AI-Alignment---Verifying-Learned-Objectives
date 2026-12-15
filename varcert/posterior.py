from __future__ import annotations
import dataclasses
import numpy as np
import torch

@dataclasses.dataclass
class PosteriorResult:
    samples: np.ndarray
    w_map: np.ndarray
    accept_rate: float

def _neg_log_post(w: torch.Tensor, dphi: torch.Tensor, prior_var: float) -> torch.Tensor:
    logits = dphi @ w
    nll = torch.nn.functional.softplus(-logits).sum()
    nlp = 0.5 * (w @ w) / prior_var
    return nll + nlp

def fitMap(dphi: np.ndarray, prior_var: float=10.0, iters: int=200, seed: int=0) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    D = torch.as_tensor(dphi, dtype=torch.float64)
    d = D.shape[1]
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = _neg_log_post(w, D, prior_var)
        loss.backward()
        return loss
    opt.step(closure)
    w_map = w.detach()
    with torch.no_grad():
        p = torch.sigmoid(D @ w_map)
        W = (p * (1 - p)).clamp_min(1e-12)
        H = (D * W[:, None]).T @ D + torch.eye(d, dtype=torch.float64) / prior_var
        cov = torch.linalg.inv(H)
        cov = 0.5 * (cov + cov.T)
    return (w_map.numpy(), cov.numpy())

def samplePosterior(dphi: np.ndarray, n_samples: int=2000, burn_in: int=1000, thin: int=2, prior_var: float=10.0, stepScale: float=0.5, seed: int=0) -> PosteriorResult:
    rng = np.random.default_rng(seed)
    w_map, cov = fitMap(dphi, prior_var=prior_var, seed=seed)
    d = w_map.shape[0]
    L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
    D = torch.as_tensor(dphi, dtype=torch.float64)

    def nlp(wNp: np.ndarray) -> float:
        return float(_neg_log_post(torch.as_tensor(wNp), D, prior_var))
    w = w_map.copy()
    cur = nlp(w)
    out = []
    nAcc = 0
    total = burn_in + n_samples * thin
    scale = stepScale * 2.38 / np.sqrt(d)
    for t in range(total):
        prop = w + scale * (L @ rng.standard_normal(d))
        new = nlp(prop)
        if np.log(rng.uniform()) < cur - new:
            w, cur = (prop, new)
            nAcc += 1
        if t >= burn_in and (t - burn_in) % thin == 0:
            out.append(w.copy())
    return PosteriorResult(samples=np.array(out), w_map=w_map, accept_rate=nAcc / total)

def improvementPosterior(samples: np.ndarray, muPi: np.ndarray, mu_ref: np.ndarray) -> np.ndarray:
    return samples @ (muPi - mu_ref)

def pessimisticScore(samples: np.ndarray, muPi: np.ndarray, mu_ref: np.ndarray, alpha: float=0.05) -> float:
    return float(np.quantile(improvementPosterior(samples, muPi, mu_ref), alpha))

def winratePosterior(samples: np.ndarray, phiPi: np.ndarray, phiRef: np.ndarray) -> np.ndarray:
    sp = samples @ phiPi.T
    sr = samples @ phiRef.T
    out = np.empty(len(samples))
    for i in range(len(samples)):
        r = np.sort(sr[i])
        out[i] = np.searchsorted(r, sp[i], side='left').sum() / (sp.shape[1] * len(r))
    return out

def goldWinrate(goldPi: np.ndarray, goldRef: np.ndarray) -> float:
    r = np.sort(np.asarray(goldRef))
    s = np.asarray(goldPi)
    return float(np.searchsorted(r, s, side='left').sum() / (len(s) * len(r)))

def standardizedImprovementPosterior(samples: np.ndarray, muPi: np.ndarray, mu_ref: np.ndarray, phiRef: np.ndarray) -> np.ndarray:
    diff = samples @ (muPi - mu_ref)
    refRewards = samples @ phiRef.T
    denom = refRewards.std(axis=1, ddof=1).clip(1e-09)
    return diff / denom
