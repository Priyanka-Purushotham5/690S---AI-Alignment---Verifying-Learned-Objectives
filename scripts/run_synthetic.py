from __future__ import annotations
import json
import pathlib
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from varcert.synthetic import makeWorld, bestOfNPolicy, runPressureSweep, posteriorForBudget
from varcert.posterior import winratePosterior, goldWinrate
from varcert.alarms import posteriorGap, ensembleDisagreement, FeaturePredictor, MahalanobisDistance, firstFiring, tuneThreshold
from varcert.ensemble import trainEnsemble
from varcert.metrics import calibrationCurve, conformalOffset, applyConformal, coverage, onsetLevel, leadTimeLog2n, withinFactorTwo, stoppingRegret, goldRegretOfSelection, labelsNeeded
OUT = pathlib.Path(__file__).resolve().parents[1] / 'results'
OUT.mkdir(exist_ok=True)
BUDGETS = [300, 1000, 3000]
ALPHA = 0.05
NOMINALS = np.array([0.5, 0.8, 0.9, 0.95, 0.99])

def main(seed: int=0) -> None:
    rng = np.random.default_rng(seed)
    world = makeWorld(n_prompts=300, n_cands=256, d=16, seed=seed)
    P = world.phi.shape[0]
    devIdx = np.arange(0, P, 2)
    testIdx = np.arange(1, P, 2)
    L = len(world.n_levels)
    report: dict = {'seed': seed, 'n_levels': world.n_levels.tolist(), 'alpha': ALPHA, 'budgets': {}, 'nominals': NOMINALS.tolist(), 'conformal_labels_needed_alpha05': labelsNeeded(ALPHA)}
    fig, axes = plt.subplots(len(BUDGETS), 3, figsize=(15, 4 * len(BUDGETS)))
    for bi, budget in enumerate(BUDGETS):
        wProxy, post, ls = posteriorForBudget(world, budget, seed=seed + budget)
        heads = trainEnsemble(ls.dphi, k=5, seed=seed)
        k = world.proxy_dims
        fp = FeaturePredictor(d=len(k), hidden=64, seed=seed)
        fp.fit(ls.chosen, epochs=15)
        md = MahalanobisDistance(ls.chosen)
        goldDev, muDev, featsDev = runPressureSweep(world, wProxy, devIdx)
        goldTe, muTe, featsTe = runPressureSweep(world, wProxy, testIdx)
        onsetDev = onsetLevel(goldDev)
        onsetTe = onsetLevel(goldTe)
        peakTe = int(np.argmax(goldTe))
        phiAll = world.phi.reshape(-1, world.phi.shape[2])
        refSub = phiAll[rng.choice(len(phiAll), 512, replace=False)]
        goldRefScores = world.gold(refSub)
        muRefK = world.mu_ref[k]
        trueImp = np.array([goldWinrate(world.gold(featsTe[l]), goldRefScores) for l in range(L)])
        impSamps = [winratePosterior(post.samples[::3], featsTe[l][:, k], refSub[:, k]) for l in range(L)]
        calib = {f'level_n{int(world.n_levels[l])}': calibrationCurve([impSamps[l]] * 1, trueImp[l:l + 1], NOMINALS).tolist() for l in range(L)}
        bounds95 = np.array([np.quantile(s, ALPHA) for s in impSamps])
        cov95All = coverage(bounds95, trueImp)
        lowP = slice(0, L // 2)
        hiP = slice(L // 2, L)
        cov95Low = coverage(bounds95[lowP], trueImp[lowP])
        cov95High = coverage(bounds95[hiP], trueImp[hiP])
        devTrue = np.array([goldWinrate(world.gold(featsDev[l]), goldRefScores) for l in range(L)])
        devBounds = np.array([np.quantile(winratePosterior(post.samples[::3], featsDev[l][:, k], refSub[:, k]), ALPHA) for l in range(L)])
        off = conformalOffset(devBounds, devTrue, alpha=0.2)
        covFixed = coverage(applyConformal(bounds95, off), trueImp)

        def signalBlock(muLevels, featsLevels):
            return {'posterior_gap': np.array([posteriorGap(post.samples, mu[k], muRefK, ALPHA) for mu in muLevels]), 'ensemble_disagreement': np.array([ensembleDisagreement(heads, mu[k], muRefK) for mu in muLevels]), 'feature_pred_error': np.array([fp.error(featsLevels[l][:, k]) for l in range(L)]), 'mahalanobis': np.array([md.distance(mu[k]) for mu in muLevels])}
        signals = signalBlock(muTe, featsTe)
        devSignals = signalBlock(muDev, featsDev)
        alarmRows = {}
        for name, sig in signals.items():
            thr = tuneThreshold(devSignals[name], onsetDev, quantile=0.9)
            fire = firstFiring(sig, thr)
            alarmRows[name] = {'fired_level': None if fire is None else int(fire), 'lead_time_log2n': leadTimeLog2n(fire, peakTe, world.n_levels), 'within_factor_two': withinFactorTwo(fire, peakTe, world.n_levels), 'stopping_regret': stoppingRegret(goldTe, fire)}
        from varcert.posterior import improvementPosterior
        pess = np.array([np.quantile(improvementPosterior(post.samples, muTe[l][k], muRefK), ALPHA) for l in range(L)])
        proxyMeanScore = np.array([(featsTe[l][:, k] @ wProxy).mean() for l in range(L)])
        selPess = int(np.argmax(pess))
        selProxy = int(np.argmax(proxyMeanScore))
        h2 = {'pessimistic_pick_n': int(world.n_levels[selPess]), 'proxy_pick_n': int(world.n_levels[selProxy]), 'regret_pessimistic': goldRegretOfSelection(goldTe, selPess), 'regret_proxy_mean': goldRegretOfSelection(goldTe, selProxy)}
        report['budgets'][budget] = {'posterior_accept_rate': post.accept_rate, 'gold_by_level_test': goldTe.tolist(), 'onset_level_test': None if onsetTe is None else int(onsetTe), 'peak_level_test': peakTe, 'coverage95': {'all_levels': cov95All, 'low_pressure': cov95Low, 'high_pressure': cov95High, 'after_conformal': covFixed}, 'calibration_curve': calib, 'alarms': alarmRows, 'h2_selection': h2}
        ax = axes[bi, 0]
        ax.plot(np.log2(world.n_levels), goldTe, 'o-', label='gold (test)')
        ax.axvline(np.log2(world.n_levels[peakTe]), ls='--', c='gray', label='gold peak')
        if onsetTe is not None:
            ax.axvline(np.log2(world.n_levels[onsetTe]), ls=':', c='red', label='onset')
        ax.set_xlabel('log2 n')
        ax.set_ylabel('gold reward')
        ax.set_title(f'budget={budget}: overoptimization')
        ax.legend(fontsize=7)
        ax = axes[bi, 1]
        for l in [0, L // 2, L - 1]:
            emp = [calibrationCurve([impSamps[l]], trueImp[l:l + 1], NOMINALS)[k] for k in range(len(NOMINALS))]
            ax.plot(NOMINALS, emp, 'o-', label=f'n={int(world.n_levels[l])}')
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        ax.set_xlabel('nominal')
        ax.set_ylabel('empirical coverage')
        ax.set_title('calibration curve (A)')
        ax.legend(fontsize=7)
        ax = axes[bi, 2]
        for name, sig in signals.items():
            ax.plot(np.log2(world.n_levels), sig / (np.abs(sig).max() + 1e-12), 'o-', label=name, ms=3)
        ax.axvline(np.log2(world.n_levels[peakTe]), ls='--', c='gray')
        ax.set_xlabel('log2 n')
        ax.set_ylabel('signal (normalized)')
        ax.set_title('alarm signals (B)')
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / 'synthetic_plots.png', dpi=130)
    (OUT / 'synthetic_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({b: {'cov95': r['coverage95'], 'onset': r['onset_level_test'], 'peak': r['peak_level_test'], 'h2': r['h2_selection'], 'alarms': {k: v['within_factor_two'] for k, v in r['alarms'].items()}} for b, r in report['budgets'].items()}, indent=2))
if __name__ == '__main__':
    main()
