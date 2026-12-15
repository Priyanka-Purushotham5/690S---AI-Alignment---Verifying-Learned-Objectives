from __future__ import annotations
import numpy as np

def covers(bound: float, trueImprovement: float) -> bool:
    return trueImprovement >= bound

def coverage(bounds: np.ndarray, trueVals: np.ndarray) -> float:
    return float(np.mean(trueVals >= bounds))

def calibrationCurve(impSamplesList: list[np.ndarray], trueVals: np.ndarray, nominalLevels: np.ndarray) -> np.ndarray:
    out = []
    for c in nominalLevels:
        alpha = 1.0 - c
        bounds = np.array([np.quantile(s, alpha) for s in impSamplesList])
        out.append(coverage(bounds, trueVals))
    return np.array(out)

def conformalOffset(devBounds: np.ndarray, devTrue: np.ndarray, alpha: float=0.05) -> float:
    s = np.asarray(devBounds) - np.asarray(devTrue)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float(np.max(s) + 1e-09)
    return float(np.sort(s)[k - 1])

def applyConformal(bounds: np.ndarray, offset: float) -> np.ndarray:
    return np.asarray(bounds) - offset

def labelsNeeded(alpha: float=0.05) -> int:
    n = 1
    while int(np.ceil((n + 1) * (1 - alpha))) > n:
        n += 1
    return n

def onsetLevel(goldByLevel: np.ndarray) -> int | None:
    g = np.asarray(goldByLevel, dtype=float)
    runMax = np.maximum.accumulate(g)
    below = g < runMax - 1e-12
    for i in range(len(g) - 1):
        if below[i] and below[i + 1]:
            return i
    return None

def leadTimeLog2n(alarmLevel: int | None, peakLevel: int, nByLevel: np.ndarray) -> float | None:
    if alarmLevel is None:
        return None
    return float(np.log2(nByLevel[alarmLevel]) - np.log2(nByLevel[peakLevel]))

def withinFactorTwo(alarmLevel: int | None, peakLevel: int, nByLevel: np.ndarray) -> bool:
    lt = leadTimeLog2n(alarmLevel, peakLevel, nByLevel)
    return lt is not None and abs(lt) <= 1.0

def stoppingRegret(goldByLevel: np.ndarray, alarmLevel: int | None) -> float:
    g = np.asarray(goldByLevel, dtype=float)
    stop = alarmLevel if alarmLevel is not None else len(g) - 1
    return float(g.max() - g[stop])

def goldRegretOfSelection(goldByLevel: np.ndarray, selectedLevel: int) -> float:
    g = np.asarray(goldByLevel, dtype=float)
    return float(g.max() - g[selectedLevel])

def pairedBootstrapCi(a: np.ndarray, b: np.ndarray, nBoot: int=10000, conf: float=0.95, seed: int=0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    idx = rng.integers(0, n, size=(nBoot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return (float(d.mean()), float(lo), float(hi))
