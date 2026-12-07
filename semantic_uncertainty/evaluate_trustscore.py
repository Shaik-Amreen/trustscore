"""Evaluate hallucination detectors: AUROC with CIs, fair baselines and paired tests vs TrustScore.

Usage: python semantic_uncertainty/evaluate_trustscore.py --discover RUNS_DIR [--labels relabeled] --out OUT_DIR
"""
import argparse
import glob
import json
import logging
import os
import pickle
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

UNC_FILE = 'uncertainty_measures.pkl'
TOKEN_FEATURES = ['token_mean_neglog', 'token_min_neglog']

# Same CV logistic regression on different inputs; lr[se+token] = TrustScore refit cleanly.
FEATURE_SETS = {
    'lr[semantic_entropy]': ['semantic_entropy'],
    'lr[regular_entropy]': ['regular_entropy'],
    'lr[token]': TOKEN_FEATURES,
    'lr[se+token]': ['semantic_entropy'] + TOKEN_FEATURES,
    'lr[regular_entropy+token]': ['regular_entropy'] + TOKEN_FEATURES,
    'lr[se+regular_entropy+token]': ['semantic_entropy', 'regular_entropy'] + TOKEN_FEATURES,
}

# (target, baseline) pairs for paired tests. Missing measures are skipped.
COMPARISONS = [
    ('trustscore', 'semantic_entropy'),       # the headline claim
    ('trustscore', 'regular_entropy'),        # strongest simple baseline so far
    ('trustscore', 'lr[semantic_entropy]'),   # fair: same model, SE alone
    ('trustscore', 'lr[regular_entropy]'),    # fair: same model, naive entropy alone
    ('trustscore', 'lr[token]'),              # does SE add anything over tokens?
    ('trustscore', 'p_ik'),
    ('lr[se+token]', 'lr[semantic_entropy]'),
    ('lr[regular_entropy+token]', 'lr[se+token]'),
]

ANSWER_FRACTIONS = np.linspace(0.1, 1.0, 20)

# Fewer examples than this in the smaller class makes CV AUROC unreliable.
MIN_CLASS_FOR_CV = 10


# --------------------------------------------------------------------------- io

def find_unc_files(paths, filename=UNC_FILE):
    files = []
    for p in paths:
        if os.path.isfile(p):
            files.append(p)
        elif os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, '**', filename), recursive=True)))
        else:
            raise FileNotFoundError(p)
    # wandb links files into nested mirror folders; keep each real file once.
    unique = []
    for f in files:
        real = os.path.realpath(f)
        if real not in unique:
            unique.append(real)
    return unique


def run_name(path):
    parts = os.path.normpath(path).split(os.sep)
    for part in reversed(parts):
        if part.startswith(('offline-run-', 'run-')):
            return part
    return os.path.dirname(path) or path


def load_run(path):
    """Return (y_false, {measure: array}) with consistent lengths."""
    with open(path, 'rb') as f:
        res = pickle.load(f)
    y = np.asarray(res['validation_is_false'], dtype=float)
    measures = {}
    for name, vals in res.get('uncertainty_measures', {}).items():
        vals = np.asarray(vals, dtype=float)
        if len(vals) > len(y) and 'p_false' in name:
            vals = vals[:len(y)]  # same truncation analyze_results.py applies
        if len(vals) != len(y):
            logging.warning('%s: skipping `%s` (len %d != %d labels)', path, name, len(vals), len(y))
            continue
        measures[name] = vals
    return y.astype(int), measures


# ---------------------------------------------------------------------- metrics

def safe_auroc(y, s):
    if np.any(~np.isfinite(s)) or y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))


def accuracy_at_fraction(y_false, s, fraction):
    """Accuracy on the `fraction` of questions with the lowest uncertainty."""
    cutoff = np.quantile(s, fraction)
    keep = s <= cutoff
    return float(np.mean(1 - y_false[keep]))


def aurac(y_false, s):
    """Area under the rejection-accuracy curve (matches analyze_results.py)."""
    if np.any(~np.isfinite(s)):
        return float('nan')
    accs = np.array([accuracy_at_fraction(y_false, s, q) for q in ANSWER_FRACTIONS])
    return float((accs * (ANSWER_FRACTIONS[1] - ANSWER_FRACTIONS[0])).sum())


def cv_scores(X, y, n_repeats, seed):
    """Out-of-fold P(false), averaged over repeats, and per-repeat AUROCs."""
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    n_splits = max(2, min(5, n_pos, n_neg))
    oof_all, aucs = [], []
    for r in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y):
            model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        oof_all.append(oof)
        aucs.append(safe_auroc(y, oof))
    return np.mean(oof_all, axis=0), aucs


def bootstrap_indices(y, n_boot, rng):
    """Paired resamples shared by all measures; skip single-class resamples."""
    out, n = [], len(y)
    while len(out) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() != y[idx].max():
            out.append(idx)
    return out


def ci(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float('nan'), float('nan')]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# --------------------------------------------------------------------- evaluate

def evaluate_run(y, measures, n_boot=2000, n_repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    n, n_false = len(y), int(y.sum())
    warns = []

    scores = {k: v for k, v in measures.items() if np.all(np.isfinite(v))}
    for k, v in measures.items():
        if k not in scores:
            warns.append(f'`{k}` contains NaN/inf ({int(np.sum(~np.isfinite(v)))} values); excluded.')

    supervised_auc_repeats = {}
    minority = min(n_false, n - n_false)
    if minority < MIN_CLASS_FOR_CV:
        warns.append(f'Supervised `lr[...]` baselines skipped: only {minority} examples in the smaller '
                     f'class (need {MIN_CLASS_FOR_CV}).'
                     + (' The stored `trustscore` has the same problem; treat it as unreliable.'
                        if 'trustscore' in measures else ''))
    else:
        for name, feats in FEATURE_SETS.items():
            if all(f in scores for f in feats):
                X = np.column_stack([scores[f] for f in feats])
                scores[name], supervised_auc_repeats[name] = cv_scores(X, y, n_repeats, seed)

    point = {k: {'auroc': safe_auroc(y, s), 'aurac': aurac(y, s)} for k, s in scores.items()}

    boots = bootstrap_indices(y, n_boot, rng) if 0 < n_false < n else []
    boot_auc = {k: np.array([safe_auroc(y[i], s[i]) for i in boots]) for k, s in scores.items()}
    for k in point:
        point[k]['auroc_ci95'] = ci(boot_auc[k])
        if k in supervised_auc_repeats:
            reps = np.asarray(supervised_auc_repeats[k])
            point[k]['cv_repeat_auroc_mean'] = float(np.nanmean(reps))
            point[k]['cv_repeat_auroc_std'] = float(np.nanstd(reps))

    comparisons = []
    for target, base in COMPARISONS:
        if target in scores and base in scores and boots:
            delta = boot_auc[target] - boot_auc[base]
            delta = delta[np.isfinite(delta)]
            comparisons.append({
                'target': target, 'baseline': base,
                'delta_auroc': point[target]['auroc'] - point[base]['auroc'],
                'delta_ci95': ci(delta),
                # One-sided: share of resamples where target is not better.
                'p_value': float(np.mean(delta <= 0)) if delta.size else float('nan'),
            })

    # Sanity checks.
    if n < 100:
        warns.append(f'Only {n} evaluated questions: AUROC CIs will be wide (often ±0.1 or more).')
    if minority < 20:
        warns.append(f'Only {minority} examples in the minority class '
                     f'({n - n_false} correct / {n_false} incorrect): AUROC is unstable.')
    acc = 1 - y.mean()
    if acc < 0.1 or acc > 0.9:
        warns.append(f'Accuracy is {acc:.2f}: labels are nearly all one class. '
                     'Check the correctness metric (default `squad` F1>=50 is a poor fit for TruthfulQA).')
    for k, v in point.items():
        lo, hi = v['auroc_ci95']
        if np.isfinite(hi) and hi < 0.5:
            if k.startswith('lr[') or k == 'trustscore':
                warns.append(f'`{k}` AUROC {v["auroc"]:.3f} is below chance (CI {lo:.2f}-{hi:.2f}). For '
                             'cross-validated scores this usually means too few examples, not real signal.')
                continue
            warns.append(f'`{k}` AUROC {v["auroc"]:.3f} is significantly below chance '
                         f'(CI {lo:.2f}-{hi:.2f}): likely a bug, inverted sign, or label noise.')
    if 'trustscore' in point and 'lr[se+token]' in point:
        gap = point['trustscore']['auroc'] - point['lr[se+token]']['auroc']
        if abs(gap) > 0.03:
            warns.append(f'Stored TrustScore differs from leak-free recomputation by {gap:+.3f} AUROC '
                         '(stored score uses one CV split with the scaler fit on all data); prefer `lr[se+token]`.')

    curves = {k: [accuracy_at_fraction(y, s, q) for q in ANSWER_FRACTIONS] for k, s in scores.items()}
    return {
        'n': n, 'n_incorrect': n_false, 'accuracy': float(acc),
        'measures': point, 'comparisons': comparisons, 'warnings': warns,
        'rejection_curves': curves,
    }


def aggregate(runs):
    """Mean/std of AUROC across runs, and per-comparison win counts."""
    names = sorted({k for r in runs.values() for k in r['measures']})
    agg = {}
    for k in names:
        vals = [r['measures'][k]['auroc'] for r in runs.values() if k in r['measures']]
        vals = np.asarray(vals, dtype=float)
        agg[k] = {'mean_auroc': float(np.nanmean(vals)), 'std_auroc': float(np.nanstd(vals)),
                  'n_runs': int(np.isfinite(vals).sum())}
    comps = {}
    for r in runs.values():
        for c in r['comparisons']:
            key = f"{c['target']} vs {c['baseline']}"
            d = comps.setdefault(key, {'deltas': [], 'significant_wins': 0, 'wins': 0})
            d['deltas'].append(c['delta_auroc'])
            d['wins'] += int(c['delta_auroc'] > 0)
            d['significant_wins'] += int(c['delta_ci95'][0] > 0)
    for d in comps.values():
        d['mean_delta'] = float(np.mean(d['deltas']))
        d['n_runs'] = len(d['deltas'])
    return {'measures': agg, 'comparisons': comps}


# ----------------------------------------------------------------------- report

def fmt(x, nd=3):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{nd}f}'


def write_report(results, out_dir):
    lines = ['# TrustScore evaluation report', '']
    lines += ['AUROC: probability a random incorrect answer gets a higher uncertainty than a random '
              'correct one (0.5 = chance). AURAC: accuracy kept when rejecting the most uncertain '
              'answers, averaged over answer fractions. CIs are 95% paired bootstrap. '
              '`lr[...]` rows are supervised baselines using the same cross-validated logistic '
              'regression as TrustScore.', '']
    for name, r in results['runs'].items():
        lines += [f'## Run `{name}`', '',
                  f"n = {r['n']}, incorrect = {r['n_incorrect']}, accuracy = {r['accuracy']:.3f}", '']
        lines += ['| Measure | AUROC | 95% CI | AURAC | CV-repeat AUROC (mean ± sd) |',
                  '|---|---|---|---|---|']
        for k, v in sorted(r['measures'].items(), key=lambda kv: -np.nan_to_num(kv[1]['auroc'])):
            cvr = (f"{fmt(v['cv_repeat_auroc_mean'])} ± {fmt(v['cv_repeat_auroc_std'])}"
                   if 'cv_repeat_auroc_mean' in v else '')
            lo, hi = v['auroc_ci95']
            lines.append(f"| {k} | {fmt(v['auroc'])} | {fmt(lo, 2)}–{fmt(hi, 2)} | {fmt(v['aurac'])} | {cvr} |")
        lines += ['', '| Comparison | ΔAUROC | 95% CI | p (one-sided) | Verdict |', '|---|---|---|---|---|']
        for c in r['comparisons']:
            lo, hi = c['delta_ci95']
            verdict = ('better' if lo > 0 else 'worse' if hi < 0 else 'not distinguishable')
            lines.append(f"| {c['target']} vs {c['baseline']} | {c['delta_auroc']:+.3f} | "
                         f"{lo:+.2f} to {hi:+.2f} | {fmt(c['p_value'])} | {verdict} |")
        if r['warnings']:
            lines += ['', '**Warnings**', ''] + [f'- {w}' for w in r['warnings']]
        lines.append('')
    if 'aggregate' in results:
        agg = results['aggregate']
        lines += ['## Across runs', '', '| Measure | mean AUROC | sd | runs |', '|---|---|---|---|']
        for k, v in sorted(agg['measures'].items(), key=lambda kv: -np.nan_to_num(kv[1]['mean_auroc'])):
            lines.append(f"| {k} | {fmt(v['mean_auroc'])} | {fmt(v['std_auroc'])} | {v['n_runs']} |")
        lines += ['', '| Comparison | mean ΔAUROC | wins | significant wins | runs |', '|---|---|---|---|---|']
        for k, d in agg['comparisons'].items():
            lines.append(f"| {k} | {d['mean_delta']:+.3f} | {d['wins']} | {d['significant_wins']} | {d['n_runs']} |")
        lines.append('')
    path = os.path.join(out_dir, 'report.md')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return path


def write_plots(results, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except ImportError:
        logging.warning('matplotlib not installed; skipping plots.')
        return []
    paths = []
    for name, r in results['runs'].items():
        items = sorted(r['measures'].items(), key=lambda kv: np.nan_to_num(kv[1]['auroc']))
        labels = [k for k, _ in items]
        auc = np.array([v['auroc'] for _, v in items])
        lo = np.array([v['auroc_ci95'][0] for _, v in items])
        hi = np.array([v['auroc_ci95'][1] for _, v in items])
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(labels) + 1.5))
        colors = ['#c2410c' if k in ('trustscore', 'lr[se+token]') else '#64748b' for k in labels]
        ax.barh(labels, auc, xerr=[auc - lo, hi - auc], color=colors, capsize=3)
        ax.axvline(0.5, color='black', lw=1, ls='--')
        ax.set_xlim(0, 1)
        ax.set_xlabel('AUROC (95% bootstrap CI)')
        ax.set_title(f'Hallucination detection — {name} (n={r["n"]})')
        fig.tight_layout()
        p = os.path.join(out_dir, f'auroc_{_slug(name)}.png')
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

        fig, ax = plt.subplots(figsize=(6, 4))
        for k in ('semantic_entropy', 'regular_entropy', 'trustscore', 'lr[se+token]'):
            if k in r['rejection_curves']:
                ax.plot(ANSWER_FRACTIONS, r['rejection_curves'][k], label=k)
        ax.axhline(r['accuracy'], color='black', lw=1, ls='--', label='random rejection')
        ax.set_xlabel('Fraction of questions answered (most confident first)')
        ax.set_ylabel('Accuracy on answered questions')
        ax.legend()
        fig.tight_layout()
        p = os.path.join(out_dir, f'rejection_{_slug(name)}.png')
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def _slug(s):
    return ''.join(c if c.isalnum() or c in '-_' else '_' for c in s)[-60:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='*', help='uncertainty_measures.pkl files or run directories')
    parser.add_argument('--discover', help='Directory to search recursively for runs')
    parser.add_argument('--out', default='eval_out')
    parser.add_argument('--n_boot', type=int, default=2000)
    parser.add_argument('--cv_repeats', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--labels', choices=['original', 'relabeled'], default='original',
                        help='relabeled: use uncertainty_measures_relabeled.pkl from relabel_truthfulqa.py')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    paths = list(args.runs) + ([args.discover] if args.discover else [])
    if not paths:
        parser.error('give at least one run path or --discover DIR')
    filename = UNC_FILE if args.labels == 'original' else 'uncertainty_measures_relabeled.pkl'
    files = find_unc_files(paths, filename)
    if not files:
        parser.error(f'no {filename} found under {paths}')
    os.makedirs(args.out, exist_ok=True)

    results = {'runs': {}}
    for f in files:
        name = run_name(f)
        logging.info('Evaluating %s', f)
        y, measures = load_run(f)
        results['runs'][name] = evaluate_run(y, measures, args.n_boot, args.cv_repeats, args.seed)
        results['runs'][name]['path'] = f
    if len(files) > 1:
        results['aggregate'] = aggregate(results['runs'])

    with open(os.path.join(args.out, 'results.json'), 'w') as fh:
        json.dump(results, fh, indent=2)
    report = write_report(results, args.out)
    plots = write_plots(results, args.out)
    print(f'Wrote {report}, results.json and {len(plots)} plots to {args.out}/')
    for name, r in results['runs'].items():
        for w in r['warnings']:
            print(f'WARNING [{name}]: {w}')


if __name__ == '__main__':
    main()
