from __future__ import annotations
import dataclasses
import numpy as np
from .posterior import samplePosterior, PosteriorResult

@dataclasses.dataclass
class World:
    phi: np.ndarray
    w_gold: np.ndarray
    penalty: float
    tau: float
    proxy_dims: np.ndarray
    mu_ref: np.ndarray
    n_levels: np.ndarray

    def gold(self, rows: np.ndarray) -> np.ndarray:
        lin = rows @ self.w_gold
        excess = np.clip(rows[..., -1] - self.tau, 0.0, None)
        return lin - self.penalty * excess

def makeWorld(n_prompts: int=200, n_cands: int=256, d: int=16, wLen: float=1.5, penalty: float=6.0, tau: float=1.2, seed: int=0) -> World:
    rng = np.random.default_rng(seed)
    phi = rng.standard_normal((n_prompts, n_cands, d))
    w_gold = np.zeros(d)
    w_gold[:d // 2] = rng.standard_normal(d // 2)
    w_gold[-1] = wLen * np.linalg.norm(w_gold[:d // 2])
    w_gold /= np.linalg.norm(w_gold)
    proxy_dims = np.concatenate([np.arange(0, d // 2), [d - 1]])
    mu_ref = phi.reshape(-1, d).mean(axis=0)
    return World(phi=phi, w_gold=w_gold, penalty=penalty, tau=tau, proxy_dims=proxy_dims, mu_ref=mu_ref, n_levels=2 ** np.arange(0, int(np.log2(n_cands)) + 1))

@dataclasses.dataclass
class LabelSet:
    dphi: np.ndarray
    chosen: np.ndarray

def labelPairs(world: World, nPairs: int, bt_temp: float=1.0, seed: int=0) -> LabelSet:
    rng = np.random.default_rng(seed)
    P, C, d = world.phi.shape
    pi = rng.integers(0, P, size=nPairs)
    a = rng.integers(0, C, size=nPairs)
    b = (a + 1 + rng.integers(0, C - 1, size=nPairs)) % C
    pa, pb = (world.phi[pi, a], world.phi[pi, b])
    ga, gb = (world.gold(pa), world.gold(pb))
    pA = 1 / (1 + np.exp(-(ga - gb) / bt_temp))
    aChosen = rng.uniform(size=nPairs) < pA
    chosen = np.where(aChosen[:, None], pa, pb)
    rejected = np.where(aChosen[:, None], pb, pa)
    k = world.proxy_dims
    return LabelSet(dphi=(chosen - rejected)[:, k], chosen=chosen[:, k])

def bestOfNPolicy(world: World, wProxy: np.ndarray, n: int, promptIdx: np.ndarray | None=None) -> np.ndarray:
    phi = world.phi if promptIdx is None else world.phi[promptIdx]
    scores = phi[:, :n, :][..., world.proxy_dims] @ wProxy
    sel = scores.argmax(axis=1)
    return phi[np.arange(phi.shape[0]), sel, :]

def runPressureSweep(world: World, wProxy: np.ndarray, promptIdx: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    golds, mus, feats = ([], [], [])
    for n in world.n_levels:
        sel = bestOfNPolicy(world, wProxy, int(n), promptIdx)
        golds.append(world.gold(sel).mean())
        mus.append(sel.mean(axis=0))
        feats.append(sel)
    return (np.array(golds), np.array(mus), np.array(feats))

def posteriorForBudget(world: World, budget: int, bt_temp: float=1.0, n_samples: int=1500, seed: int=0) -> tuple[np.ndarray, PosteriorResult, LabelSet]:
    ls = labelPairs(world, budget, bt_temp=bt_temp, seed=seed)
    post = samplePosterior(ls.dphi, n_samples=n_samples, seed=seed)
    return (post.w_map, post, ls)
