from __future__ import annotations
import numpy as np
from .posterior import fitMap

def trainEnsemble(dphi: np.ndarray, k: int=5, prior_var: float=10.0, seed: int=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = dphi.shape[0]
    heads = []
    for j in range(k):
        idx = rng.integers(0, n, size=n)
        w, _ = fitMap(dphi[idx], prior_var=prior_var, seed=seed + j)
        heads.append(w)
    return np.array(heads)
