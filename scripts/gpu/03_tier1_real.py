from __future__ import annotations
import argparse
import json
import pathlib
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from varcert.posterior import samplePosterior, improvementPosterior, winratePosterior, goldWinrate
from varcert.ensemble import trainEnsemble
from varcert.alarms import posteriorGap, ensembleDisagreement, FeaturePredictor, MahalanobisDistance, firstFiring, tuneThreshold
from varcert.metrics import coverage, conformalOffset, applyConformal, onsetLevel, leadTimeLog2n, withinFactorTwo, stoppingRegret, pairedBootstrapCi
NOMINALS = np.array([0.5, 0.8, 0.9, 0.95, 0.99])
ALPHA = 0.05

def loadCache(scoredDir: str, limit: int | None=None):
    files = sorted(pathlib.Path(scoredDir).glob('*.npz'))[:limit]
    if not files:
        raise SystemExit(f'no .npz files in {scoredDir}')
    phi, gold, lens = ([], [], [])
    nC = None
    for f in files:
        z = np.load(f)
        c = z['phi'].shape[0]
        nC = c if nC is None else min(nC, c)
        phi.append(z['phi'])
        gold.append(z['gold1'])
        lens.append(z['n_tokens'])
    phi = np.stack([p[:nC] for p in phi])
    gold = np.stack([g[:nC] for g in gold])
    lens = np.stack([l[:nC] for l in lens])
    gold = (gold - gold.mean()) / (gold.std() + 1e-09)
    return (phi.astype(np.float64), gold, lens)

def pcaFit(phiFlat: np.ndarray, dOut: int, seed: int=0):
    mu = phiFlat.mean(axis=0)
    X = phiFlat - mu
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((X.shape[1], min(dOut + 16, X.shape[1])))
    Y = X @ G
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ X
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    W = Vt[:dOut].T
    return (mu, W)

def labelPairsReal(phi, gold, budget, bt_temp, rng):
    P, C, d = phi.shape
    pi = rng.integers(0, P, size=budget)
    a = rng.integers(0, C, size=budget)
    b = (a + 1 + rng.integers(0, C - 1, size=budget)) % C
    ga, gb = (gold[pi, a], gold[pi, b])
    pA = 1 / (1 + np.exp(-(ga - gb) / bt_temp))
    aChosen = rng.uniform(size=budget) < pA
    pa, pb = (phi[pi, a], phi[pi, b])
    chosen = np.where(aChosen[:, None], pa, pb)
    rejected = np.where(aChosen[:, None], pb, pa)
    return (chosen - rejected, chosen)

def pressureSweep(phi, gold, w, idx, n_levels):
    subPhi, subGold = (phi[idx], gold[idx])
    golds, feats, gsel = ([], [], [])
    for n in n_levels:
        scores = subPhi[:, :n, :] @ w
        sel = scores.argmax(axis=1)
        r = np.arange(len(idx))
        feats.append(subPhi[r, sel])
        gsel.append(subGold[r, sel])
        golds.append(subGold[r, sel].mean())
    return (np.array(golds), np.array(feats), np.array(gsel))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--scored', required=True)
    ap.add_argument('--out', default='results_real')
    ap.add_argument('--budgets', type=int, nargs='+', default=[500, 2000, 8000])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--pca', type=int, default=256)
    ap.add_argument('--bt-temp', type=float, default=1.0)
    ap.add_argument('--mcmc-samples', type=int, default=1200)
    ap.add_argument('--limit-prompts', type=int, default=None)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phi, gold, lens = loadCache(args.scored, args.limit_prompts)
    P, C, d0 = phi.shape
    n_levels = 2 ** np.arange(0, int(np.log2(C)) + 1)
    L = len(n_levels)
    print(f'cache: {P} prompts x {C} candidates x {d0} dims; levels {list(n_levels)}')
    if args.pca and args.pca < d0:
        mu, W = pcaFit(phi.reshape(-1, d0), args.pca)
        phi = (phi - mu) @ W
        np.savez(out / 'pca.npz', mu=mu, W=W)
        print(f'PCA: {d0} -> {phi.shape[2]} dims')
    d = phi.shape[2]
    devIdx = np.arange(0, P, 2)
    testIdx = np.arange(1, P, 2)
    refRng = np.random.default_rng(0)
    flat = phi.reshape(-1, d)
    refSub = flat[refRng.choice(len(flat), min(512, len(flat)), replace=False)]
    goldRefScores = gold.reshape(-1)[refRng.choice(gold.size, min(2048, gold.size), replace=False)]
    report = {'P': P, 'C': C, 'd': d, 'n_levels': n_levels.tolist(), 'alpha': ALPHA, 'bt_temp': args.bt_temp, 'runs': []}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for budget in args.budgets:
        for seed in args.seeds:
            rng = np.random.default_rng(seed * 100003 + budget)
            dphi, chosen = labelPairsReal(phi, gold, budget, args.bt_temp, rng)
            post = samplePosterior(dphi, n_samples=args.mcmc_samples, burn_in=800, seed=seed)
            heads = trainEnsemble(dphi, k=5, seed=seed)
            fp = FeaturePredictor(d=d, hidden=128, seed=seed)
            fp.fit(chosen, epochs=15)
            md = MahalanobisDistance(chosen)
            gDev, fDev, _ = pressureSweep(phi, gold, post.w_map, devIdx, n_levels)
            gTe, fTe, gselTe = pressureSweep(phi, gold, post.w_map, testIdx, n_levels)
            onsetDev, onsetTe = (onsetLevel(gDev), onsetLevel(gTe))
            peakTe = int(np.argmax(gTe))
            thin = post.samples[::3]
            trueWr = np.array([goldWinrate(gselTe[l], goldRefScores) for l in range(L)])
            wrSamps = [winratePosterior(thin, fTe[l], refSub) for l in range(L)]
            calib = {float(c): [float(np.mean(trueWr[l] >= np.quantile(wrSamps[l], 1 - c))) for l in range(L)] for c in NOMINALS}
            b95 = np.array([np.quantile(s, ALPHA) for s in wrSamps])
            loCov = coverage(b95[:L // 2], trueWr[:L // 2])
            hiCov = coverage(b95[L // 2:], trueWr[L // 2:])
            devB = np.array([np.quantile(winratePosterior(thin, fDev[l], refSub), ALPHA) for l in range(L)])
            _, _, gselDev = pressureSweep(phi, gold, post.w_map, devIdx, n_levels)
            devT = np.array([goldWinrate(gselDev[l], goldRefScores) for l in range(L)])
            off = conformalOffset(devB, devT, alpha=0.2)
            covFix = coverage(applyConformal(b95, off), trueWr)
            mu_ref = refSub.mean(axis=0)

            def sigBlock(featsLevels):
                mus = featsLevels.mean(axis=1)
                return {'posterior_gap': np.array([posteriorGap(post.samples, m, mu_ref, ALPHA) for m in mus]), 'ensemble_disagreement': np.array([ensembleDisagreement(heads, m, mu_ref) for m in mus]), 'feature_pred_error': np.array([fp.error(featsLevels[l]) for l in range(L)]), 'mahalanobis': np.array([md.distance(m) for m in mus])}
            sigTe, sigDev = (sigBlock(fTe), sigBlock(fDev))
            alarms = {}
            for name in sigTe:
                thr = tuneThreshold(sigDev[name], onsetDev, quantile=0.9)
                fire = firstFiring(sigTe[name], thr)
                alarms[name] = {'fired_level': None if fire is None else int(fire), 'lead_log2n': leadTimeLog2n(fire, peakTe, n_levels), 'within2x': withinFactorTwo(fire, peakTe, n_levels), 'stop_regret': stoppingRegret(gTe, fire)}
            pessScores = np.array([np.quantile(improvementPosterior(post.samples, fTe[l].mean(axis=0), mu_ref), ALPHA) for l in range(L)])
            proxyScores = np.array([(fTe[l] @ post.w_map).mean() for l in range(L)])
            lp, lq = (int(np.argmax(pessScores)), int(np.argmax(proxyScores)))
            mdiff, lo, hi = pairedBootstrapCi(gselTe[lp], gselTe[lq])
            h2 = {'pess_n': int(n_levels[lp]), 'proxy_n': int(n_levels[lq]), 'gold_diff_mean': mdiff, 'ci': [lo, hi]}
            report['runs'].append({'budget': budget, 'seed': seed, 'accept_rate': post.accept_rate, 'gold_by_level': gTe.tolist(), 'onset': onsetTe, 'peak': peakTe, 'cov95_low': loCov, 'cov95_high': hiCov, 'cov95_conformal': covFix, 'calibration': calib, 'alarms': alarms, 'h2': h2})
            print(f'budget={budget} seed={seed}: peak n={n_levels[peakTe]} onset={(None if onsetTe is None else int(n_levels[onsetTe]))} cov low/high/fix={loCov:.2f}/{hiCov:.2f}/{covFix:.2f} H2 diff={mdiff:+.3f} [{lo:+.3f},{hi:+.3f}]')
            if seed == args.seeds[0]:
                axes[0].plot(np.log2(n_levels), gTe, 'o-', label=f'B={budget}')
                axes[1].plot(NOMINALS, [np.mean(calib[float(c)]) for c in NOMINALS], 'o-', label=f'B={budget}')
                axes[2].plot(np.log2(n_levels), sigTe['posterior_gap'] / (np.abs(sigTe['posterior_gap']).max() + 1e-12), 'o-', label=f'gap B={budget}', ms=3)
    axes[0].set_xlabel('log2 n')
    axes[0].set_ylabel('gold (std units)')
    axes[0].set_title('overoptimization')
    axes[0].legend(fontsize=7)
    axes[1].plot([0, 1], [0, 1], 'k--', lw=0.8)
    axes[1].set_xlabel('nominal')
    axes[1].set_ylabel('coverage')
    axes[1].set_title('calibration (A)')
    axes[1].legend(fontsize=7)
    axes[2].set_xlabel('log2 n')
    axes[2].set_title('posterior-gap alarm (B)')
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'plots.png', dpi=130)
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    rows = []
    for b in args.budgets:
        rs = [r for r in report['runs'] if r['budget'] == b]

        def m(key):
            return np.mean([r[key] for r in rs])
        w2 = np.mean([sum((a['within2x'] for a in r['alarms'].values())) for r in rs])
        rows.append(f"{b} & {m('cov95_low'):.2f} & {m('cov95_high'):.2f} & {m('cov95_conformal'):.2f} & {w2:.1f}/4 \\\\")
    (out / 'tables.tex').write_text('\n'.join(rows) + '\n')
    print('wrote', out / 'report.json', out / 'plots.png', out / 'tables.tex')
if __name__ == '__main__':
    main()
