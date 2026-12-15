import numpy as np
import pytest
from varcert.posterior import fitMap, samplePosterior, improvementPosterior, pessimisticScore
from varcert.metrics import coverage, calibrationCurve, conformalOffset, applyConformal, labelsNeeded, onsetLevel, leadTimeLog2n, withinFactorTwo, stoppingRegret, pairedBootstrapCi
from varcert.alarms import posteriorGap, ensembleDisagreement, FeaturePredictor, MahalanobisDistance, firstFiring, tuneThreshold
from varcert.ensemble import trainEnsemble

def _bt_data(n=4000, d=8, seed=0, w_true=None):
    rng = np.random.default_rng(seed)
    if w_true is None:
        w_true = rng.standard_normal(d)
    dphi = rng.standard_normal((n, d))
    p = 1 / (1 + np.exp(-(dphi @ w_true)))
    keep = rng.uniform(size=n) < p
    dphi[~keep] *= -1
    return (dphi, w_true)

def testMapRecoversDirection():
    dphi, w_true = _bt_data()
    w_map, cov = fitMap(dphi)
    cos = w_map @ w_true / (np.linalg.norm(w_map) * np.linalg.norm(w_true))
    assert cos > 0.95
    assert np.all(np.linalg.eigvalsh(cov) > 0)

def testMcmcReasonableAcceptanceAndSpread():
    dphi, w_true = _bt_data(n=2000)
    post = samplePosterior(dphi, n_samples=500, burn_in=300, seed=1)
    assert 0.1 < post.accept_rate < 0.7
    assert np.linalg.norm(post.samples.mean(0) - post.w_map) < 0.5

def testWellSpecifiedCoverageNearNominal():
    rng = np.random.default_rng(42)
    hits = []
    for rep in range(40):
        d = 6
        w_true = rng.standard_normal(d)
        dphi, _ = _bt_data(n=600, d=d, seed=100 + rep, w_true=w_true)
        post = samplePosterior(dphi, n_samples=400, burn_in=300, seed=rep)
        muPi = rng.standard_normal(d) * 0.3
        mu_ref = np.zeros(d)
        bound = pessimisticScore(post.samples, muPi, mu_ref, alpha=0.05)
        trueImp = w_true @ (muPi - mu_ref)
        hits.append(trueImp >= bound)
    cov = np.mean(hits)
    assert cov >= 0.85, f'coverage {cov} too far below nominal 0.95'

def testConformalRestoresCoverage():
    rng = np.random.default_rng(0)
    true = rng.standard_normal(400)
    bounds = true + rng.normal(0.3, 0.5, size=400)
    devB, devT = (bounds[:200], true[:200])
    teB, teT = (bounds[200:], true[200:])
    assert coverage(teB, teT) < 0.5
    off = conformalOffset(devB, devT, alpha=0.05)
    fixed = applyConformal(teB, off)
    assert coverage(fixed, teT) >= 0.9

def testLabelsNeeded():
    assert labelsNeeded(0.05) == 19
    assert labelsNeeded(0.1) == 9

def testOnsetAndLeadtime():
    gold = np.array([0.1, 0.3, 0.5, 0.6, 0.55, 0.4, 0.2])
    n_levels = 2 ** np.arange(7)
    onset = onsetLevel(gold)
    assert onset == 4
    peak = int(np.argmax(gold))
    assert peak == 3
    assert leadTimeLog2n(4, peak, n_levels) == 1.0
    assert withinFactorTwo(4, peak, n_levels)
    assert not withinFactorTwo(6, peak, n_levels)
    assert leadTimeLog2n(None, peak, n_levels) is None
    assert stoppingRegret(gold, None) == pytest.approx(0.6 - 0.2)
    assert stoppingRegret(gold, 3) == pytest.approx(0.0)

def testOnsetNoneWhenMonotone():
    assert onsetLevel(np.array([0.1, 0.2, 0.3, 0.4])) is None

def testAlarmHelpers():
    sig = np.array([0.1, 0.2, 0.9, 1.5])
    assert firstFiring(sig, 0.5) == 2
    assert firstFiring(sig, 2.0) is None
    thr = tuneThreshold(sig, dev_onset=2, quantile=0.95)
    assert thr < 0.5

def testEnsembleAndSignalsRun():
    dphi, w_true = _bt_data(n=1500, d=6)
    heads = trainEnsemble(dphi, k=3)
    assert heads.shape == (3, 6)
    post = samplePosterior(dphi, n_samples=300, burn_in=200)
    muPi, mu_ref = (np.ones(6) * 0.2, np.zeros(6))
    assert posteriorGap(post.samples, muPi, mu_ref) > 0
    assert ensembleDisagreement(heads, muPi, mu_ref) >= 0
    rng = np.random.default_rng(0)
    trainPhi = rng.standard_normal((800, 6))
    fp = FeaturePredictor(d=6, hidden=32)
    fp.fit(trainPhi, epochs=10)
    inDist = fp.error(rng.standard_normal((200, 6)))
    outDist = fp.error(rng.standard_normal((200, 6)) * 4 + 3)
    assert outDist > inDist
    md = MahalanobisDistance(trainPhi)
    assert md.distance(np.zeros(6)) < md.distance(np.ones(6) * 5)

def testPairedBootstrap():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 300)
    b = rng.normal(0.0, 1.0, 300)
    m, lo, hi = pairedBootstrapCi(a, b)
    assert lo > 0 and lo < m < hi
    m2, lo2, hi2 = pairedBootstrapCi(a, a + rng.normal(0, 0.01, 300))
    assert lo2 < 0 < hi2
