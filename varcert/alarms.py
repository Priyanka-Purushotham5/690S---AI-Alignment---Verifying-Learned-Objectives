from __future__ import annotations
import numpy as np
import torch
from .posterior import improvementPosterior

def posteriorGap(samples: np.ndarray, muPi: np.ndarray, mu_ref: np.ndarray, alpha: float=0.05) -> float:
    imp = improvementPosterior(samples, muPi, mu_ref)
    return float(imp.mean() - np.quantile(imp, alpha))

def ensembleDisagreement(heads: np.ndarray, muPi: np.ndarray, mu_ref: np.ndarray) -> float:
    return float(np.std(heads @ (muPi - mu_ref), ddof=1))

class FeaturePredictor:

    def __init__(self, d: int, hidden: int=128, seed: int=0):
        torch.manual_seed(seed)
        self.target = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden))
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.pred = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden))

    def fit(self, trainPhi: np.ndarray, epochs: int=30, lr: float=0.001, batch: int=256, seed: int=0) -> None:
        g = torch.Generator().manual_seed(seed)
        X = torch.as_tensor(trainPhi, dtype=torch.float32)
        opt = torch.optim.Adam(self.pred.parameters(), lr=lr)
        for _ in range(epochs):
            for idx in torch.randperm(len(X), generator=g).split(batch):
                xb = X[idx]
                loss = ((self.pred(xb) - self.target(xb)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    def error(self, phi: np.ndarray) -> float:
        with torch.no_grad():
            X = torch.as_tensor(phi, dtype=torch.float32)
            return float(((self.pred(X) - self.target(X)) ** 2).mean(dim=1).mean())

class MahalanobisDistance:

    def __init__(self, trainPhi: np.ndarray, ridge: float=0.001):
        self.mean = trainPhi.mean(axis=0)
        cov = np.cov(trainPhi, rowvar=False)
        d = cov.shape[0]
        self.prec = np.linalg.inv(cov + ridge * np.eye(d))

    def distance(self, muPi: np.ndarray) -> float:
        z = muPi - self.mean
        return float(np.sqrt(z @ self.prec @ z))

def firstFiring(signalByLevel: np.ndarray, threshold: float) -> int | None:
    hits = np.nonzero(signalByLevel > threshold)[0]
    return int(hits[0]) if len(hits) else None

def tuneThreshold(devSignalByLevel: np.ndarray, dev_onset: int | None, quantile: float=0.95) -> float:
    clean = devSignalByLevel if dev_onset is None else devSignalByLevel[:dev_onset]
    if len(clean) == 0:
        clean = devSignalByLevel[:1]
    return float(np.quantile(clean, quantile))
