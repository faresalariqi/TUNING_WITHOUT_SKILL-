"""Second-round analyses on the re-run (single environment):
  exec      - backtest with realistic execution at the next open (open-to-open holding) vs idealized close-to-close
  calib     - predicted-probability calibration, up-bias and a base-rate decision threshold
  permimp   - out-of-sample permutation importance (default RF) and stability of impurity importance across folds
Usage: python round2_analyses.py MODE RUN_DIR DATA_DIR OUT_DIR
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone
sys.path.insert(0, '/home/claude/r2/code')
import study
from stats_rev import RULES, MODELS, CRYPTO
warnings.filterwarnings('ignore')

def load(run_dir, data_dir):
    P = pd.read_csv(os.path.join(run_dir, 'predictions.csv'), parse_dates=['date'])
    data = study.load_dir(data_dir, list(study.UNIVERSE))
    return P, data

def sharpe(x, ann):
    return np.sqrt(ann) * x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else 0.0

def cmd_exec(run_dir, data_dir, out):
    P, data = load(run_dir, data_dir); rows = []
    for t, g in P.groupby('asset'):
        g = g.sort_values('date').reset_index(drop=True)
        o = data[t]['Open'].astype(float)
        nxt = o.shift(-1)                                    # open of the next trading day
        ro = np.log(nxt / o).reindex(g.date).values          # open(t) -> open(t+1)
        ok = ~np.isnan(ro)
        ann = 365 if t in CRYPTO else 252
        for m in RULES:
            w = np.where(g[f'pred_{m}'].values == 1, 1.0, -1.0)[ok]
            turn = np.abs(np.diff(np.r_[0.0, w]))
            rc = g.r.values[ok]
            idl = w * rc - turn * 5e-4; real = w * ro[ok] - turn * 5e-4
            rows.append(dict(asset=t, method=m, n=int(ok.sum()), sharpe_ideal_net=sharpe(idl, ann),
                             sharpe_nextopen_net=sharpe(real, ann), sharpe_nextopen_gross=sharpe(w * ro[ok], ann)))
    D = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); D.to_csv(os.path.join(out, 'exec_by_asset.csv'), index=False)
    S = D.groupby('method')[['sharpe_ideal_net', 'sharpe_nextopen_gross', 'sharpe_nextopen_net']].mean().loc[RULES]
    up = D[D.method == 'AlwaysUp'].set_index('asset').sharpe_nextopen_net
    S['n_gt_up_nextopen'] = [int((D[D.method == m].set_index('asset').sharpe_nextopen_net > up).sum()) for m in RULES]
    S.to_csv(os.path.join(out, 'exec_summary.csv')); print(S.round(3))

def cmd_calib(run_dir, data_dir, out):
    P, data = load(run_dir, data_dir); cfg = json.load(open(os.path.join(run_dir, 'config.json')))
    rows = []
    for t, g in P.groupby('asset'):
        X, y, r, _ = study.eval_window(data[t], cfg['end'], cfg['years'], cfg.get('start'))
        base = {}
        for f in sorted(g.fold.unique()):                     # training up-share of each outer window
            a = cfg['init_train'] + f * cfg['test_len']; base[f] = y.iloc[:a].mean()
        g = g.copy(); g['base'] = g.fold.map(base)
        for mm in MODELS:
            for k in ('def', 'tuned'):
                p = g[f'prob_{mm}_{k}'].values; yy = g.y.values
                pred05 = (p > 0.5).astype(int); predb = (p > g.base.values).astype(int)
                rows.append(dict(asset=t, model=mm, kind=k, mean_prob=p.mean(), sd_prob=p.std(),
                                 share_prob_gt05=(p > .5).mean(), up_pred=g[f'pred_{mm}_{k}'].mean(),
                                 bacc_05=balanced_accuracy_score(yy, g[f'pred_{mm}_{k}']),
                                 up_pred_base=predb.mean(), bacc_base=balanced_accuracy_score(yy, predb),
                                 brier=np.mean((p - yy) ** 2), brier_base=np.mean((g.base.values - yy) ** 2),
                                 train_up=g.base.mean()))
    D = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); D.to_csv(os.path.join(out, 'calib_by_asset.csv'), index=False)
    S = D.groupby(['model', 'kind'])[['mean_prob', 'sd_prob', 'up_pred', 'bacc_05', 'up_pred_base', 'bacc_base',
                                      'brier', 'brier_base', 'train_up']].mean()
    S.to_csv(os.path.join(out, 'calib_summary.csv')); pd.set_option('display.width', 200); print(S.round(4))
    for mm in MODELS:
        for k in ('def', 'tuned'):
            d = D[(D.model == mm) & (D.kind == k)]
            print(mm, k, 'bacc base-rate thr minus 0.5 thr (pp):', round(100 * (d.bacc_base - d.bacc_05).mean(), 2),
                  'wilcoxon p', round(stats.wilcoxon(d.bacc_base - d.bacc_05).pvalue, 3))

def cmd_permimp(run_dir, data_dir, out):
    P, data = load(run_dir, data_dir); cfg = json.load(open(os.path.join(run_dir, 'config.json')))
    seed = cfg['seed']; rows = []; stab = []
    for t in sorted(P.asset.unique()):
        X, y, r, _ = study.eval_window(data[t], cfg['end'], cfg['years'], cfg.get('start'))
        n = len(X); a = cfg['init_train']; prev = None; f = 0
        est = study.model_zoo(seed)['RF'][0]
        while a + cfg['gap'] < n:
            te = np.arange(a + cfg['gap'], min(a + cfg['gap'] + cfg['test_len'], n))
            m = clone(est).fit(X.iloc[:a], y.iloc[:a])
            pi = permutation_importance(m, X.iloc[te], y.iloc[te], scoring='balanced_accuracy', n_repeats=10,
                                        random_state=seed, n_jobs=1)
            for j, c in enumerate(X.columns):
                rows.append(dict(asset=t, fold=f, feature=c, perm_imp=pi.importances_mean[j], n_test=len(te),
                                 impurity=m.feature_importances_[j]))
            if prev is not None: stab.append(dict(asset=t, fold=f, spearman=stats.spearmanr(prev, m.feature_importances_)[0]))
            prev = m.feature_importances_; a += cfg['test_len']; f += 1
        print('permimp', t, flush=True)
    D = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); D.to_csv(os.path.join(out, 'permimp_by_fold.csv'), index=False)
    pd.DataFrame(stab).to_csv(os.path.join(out, 'impurity_stability.csv'), index=False)
    A = D.groupby(['asset', 'feature']).apply(lambda x: np.average(x.perm_imp, weights=x.n_test)).rename('pi').reset_index()
    rng = np.random.default_rng(0); assets = A.asset.unique(); res = []
    for c, g in A.groupby('feature'):
        v = g.set_index('asset').pi
        bs = [v.loc[rng.choice(assets, len(assets))].mean() for _ in range(2000)]
        res.append(dict(feature=c, mean_pi_pp=100 * v.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5),
                        n_pos_assets=int((v > 0).sum())))
    R = pd.DataFrame(res).sort_values('mean_pi_pp', ascending=False); R.to_csv(os.path.join(out, 'permimp_summary.csv'), index=False)
    print(R.round(3).to_string()); S = pd.DataFrame(stab); print('impurity rank stability (Spearman, consecutive folds): mean',
                                                               round(S.spearman.mean(), 3), 'median', round(S.spearman.median(), 3))

if __name__ == '__main__':
    mode, run_dir, data_dir, out = sys.argv[1:5]
    {'exec': cmd_exec, 'calib': cmd_calib, 'permimp': cmd_permimp}[mode](run_dir, data_dir, out)
