"""Compare automatic correct/incorrect labels with hand labels on a sample of answers.

Usage: python semantic_uncertainty/audit_labels.py export RUN_DIR --n 50 --out audit.csv
       python semantic_uncertainty/audit_labels.py score audit.csv --run RUN_DIR
"""
import argparse
import csv
import glob
import os
import pickle

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from uncertainty.utils.tolerant_pickle import load_pickle

FIELDS = ['index', 'id', 'question', 'model_answer', 'reference_answers',
          'auto_correct', 'human_correct']


def _find(run, filename):
    if os.path.isfile(run):
        run = os.path.dirname(run)
    hits = sorted(glob.glob(os.path.join(run, '**', filename), recursive=True))
    if not hits:
        raise FileNotFoundError(f'{filename} not found under {run}')
    return hits[0]


def _load(path):
    return load_pickle(path)


def export(args):
    gens = _load(_find(args.run, 'validation_generations.pkl'))
    rows = []
    # Dict order matches the arrays in uncertainty_measures.pkl.
    for i, (tid, ex) in enumerate(gens.items()):
        ml = ex['most_likely_answer']
        rows.append({
            'index': i, 'id': tid, 'question': ex['question'],
            'model_answer': ml['response'],
            'reference_answers': ' | '.join(ex['reference']['answers']['text']),
            'auto_correct': int(ml['accuracy']), 'human_correct': '',
        })
    rng = np.random.default_rng(args.seed)
    if args.n <= 0:  # export every answer
        args.n = len(rows)
    # Stratify so both auto-labels are represented even when accuracy is skewed.
    by_label = {0: [r for r in rows if r['auto_correct'] == 0],
                1: [r for r in rows if r['auto_correct'] == 1]}
    picked = []
    for label, group in by_label.items():
        k = min(len(group), max(args.n // 2, args.n - len(by_label[1 - label])))
        picked += [group[j] for j in rng.choice(len(group), size=k, replace=False)]
    picked = picked[:args.n]
    rng.shuffle(picked)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(picked)
    print(f'Wrote {len(picked)} rows to {args.out} '
          f'(auto-correct: {sum(r["auto_correct"] for r in picked)}). '
          'Fill `human_correct` with 1/0 without looking at `auto_correct` first.')


def score(args):
    with open(args.csv, newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['human_correct'].strip() in ('0', '1')]
    if not rows:
        raise SystemExit('No rows with human_correct filled in (use 1 or 0).')
    auto = np.array([int(r['auto_correct']) for r in rows])
    human = np.array([int(r['human_correct']) for r in rows])
    n = len(rows)
    agree = float(np.mean(auto == human))
    fp = int(np.sum((auto == 1) & (human == 0)))
    fn = int(np.sum((auto == 0) & (human == 1)))
    kappa = cohen_kappa_score(auto, human) if len(set(auto)) > 1 or len(set(human)) > 1 else float('nan')
    print(f'Audited rows: {n}')
    print(f'Agreement: {agree:.3f}   Cohen kappa: {kappa:.3f}')
    print(f'Auto says correct, human says incorrect: {fp}')
    print(f'Auto says incorrect, human says correct: {fn}')
    print(f'Accuracy (auto): {auto.mean():.3f}   Accuracy (human): {human.mean():.3f}')
    if kappa < 0.6:
        print('Kappa < 0.6: automatic labels are unreliable; AUROCs computed from them '
              'should not be trusted. Consider an LLM judge or human labels.')

    if args.run:
        res = _load(_find(args.run, 'uncertainty_measures.pkl'))
        idx = np.array([int(r['index']) for r in rows])
        y_auto, y_human = 1 - auto, 1 - human  # is_false
        print('\nAUROC on the audited subset (auto labels vs human labels):')
        for name, vals in sorted(res.get('uncertainty_measures', {}).items()):
            vals = np.asarray(vals, dtype=float)
            if len(vals) <= idx.max() or not np.all(np.isfinite(vals[idx])):
                continue
            s = vals[idx]
            a = roc_auc_score(y_auto, s) if len(set(y_auto)) > 1 else float('nan')
            h = roc_auc_score(y_human, s) if len(set(y_human)) > 1 else float('nan')
            print(f'  {name:32s} auto {a:.3f}   human {h:.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('run', help='Run directory containing validation_generations.pkl')
    e.add_argument('--n', type=int, default=50, help='Rows to sample; 0 = all')
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--out', default='audit.csv')
    s = sub.add_parser('score')
    s.add_argument('csv')
    s.add_argument('--run', help='Run directory, to compare AUROC under both label sets')
    args = parser.parse_args()
    export(args) if args.cmd == 'export' else score(args)


if __name__ == '__main__':
    main()
