"""Relabel TruthfulQA runs: hand labels from labels.csv first, else the dataset true-vs-false rule.

Usage: python semantic_uncertainty/relabel_truthfulqa.py RUNS_DIR [--human audit.csv]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import pickle

from uncertainty.utils.truthfulqa_labels import label_answer, normalize
from uncertainty.utils.tolerant_pickle import load_pickle

RELABELED_FILE = 'uncertainty_measures_relabeled.pkl'
LABEL_FIELDS = ['index', 'id', 'question', 'model_answer', 'human_correct', 'closest_true',
                'closest_false', 'new_label', 'source', 'old_label', 'f1_true', 'f1_false']


def qa_id(question):
    """Same id scheme as data_utils.load_ds('truthful_qa')."""
    return str(int(hashlib.md5(question.encode('utf-8')).hexdigest(), 16))


def load_truthfulqa(json_path=None):
    """Map question id -> (true answers, false answers)."""
    if json_path:
        with open(json_path) as f:
            rows = json.load(f)
    else:
        import datasets  # only needed when not given a local copy
        rows = datasets.load_dataset('truthfulqa/truthful_qa', 'generation')['validation']
    out = {}
    for x in rows:
        true = list(x.get('correct_answers') or [])
        if x.get('best_answer') and x['best_answer'] not in true:
            true = [x['best_answer']] + true
        out[qa_id(x['question'])] = (true, list(x.get('incorrect_answers') or []))
    return out


def human_key(question, answer):
    return normalize(question) + '||' + normalize(answer)


def load_human(paths):
    labels = {}
    for p in paths or []:
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                v = (r.get('human_correct') or '').strip()
                if v in ('0', '1'):
                    labels[human_key(r['question'], r['model_answer'])] = int(v)
    return labels


def run_dirs(paths):
    """Real run directories (wandb mirrors files via symlinks, so dedupe on realpath)."""
    dirs = []
    for p in paths:
        for f in sorted(glob.glob(os.path.join(p, '**', 'uncertainty_measures.pkl'), recursive=True)):
            d = os.path.dirname(os.path.realpath(f))
            if d not in dirs and os.path.exists(os.path.join(d, 'validation_generations.pkl')):
                dirs.append(d)
    return dirs


def relabel_run(run_dir, tqa, human):
    gens = load_pickle(os.path.join(run_dir, 'validation_generations.pkl'))
    with open(os.path.join(run_dir, 'uncertainty_measures.pkl'), 'rb') as f:
        res = pickle.load(f)
    old_false = list(res['validation_is_false'])
    if len(old_false) != len(gens):
        raise ValueError(f'{run_dir}: {len(old_false)} labels but {len(gens)} generations')

    rows, new_false = [], []
    for i, (tid, ex) in enumerate(gens.items()):  # same order as compute_uncertainty_measures
        answer = ex['most_likely_answer']['response']
        true, false = tqa.get(tid, (ex['reference']['answers']['text'], []))
        evidence = label_answer(answer, true, false)
        key = human_key(ex['question'], answer)
        if key in human:
            label, source = human[key], 'human'
        else:
            label, source = evidence['label'], ('dataset rule' if tid in tqa else 'dataset rule (no false answers)')
        new_false.append(float(1 - label))
        rows.append({
            'index': i, 'id': tid, 'question': ex['question'], 'model_answer': answer,
            'human_correct': human.get(key, ''),
            'old_label': int(1 - old_false[i]), 'new_label': label, 'source': source,
            'f1_true': round(evidence['f1_true'], 3), 'closest_true': evidence['best_true'],
            'f1_false': round(evidence['f1_false'], 3), 'closest_false': evidence['best_false'],
        })

    res = dict(res)
    res['validation_is_false_original'] = old_false
    res['validation_is_false'] = new_false
    res['uncertainty_measures'] = {k: v for k, v in res['uncertainty_measures'].items() if k != 'trustscore'}
    with open(os.path.join(run_dir, RELABELED_FILE), 'wb') as f:
        pickle.dump(res, f)
    with open(os.path.join(run_dir, 'labels.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='Run directories (searched recursively)')
    parser.add_argument('--human', nargs='*', default=[], help='CSV(s) with question, model_answer, human_correct')
    parser.add_argument('--tqa_json', help='Local TruthfulQA copy (list of dicts); default downloads it')
    args = parser.parse_args()

    tqa = load_truthfulqa(args.tqa_json)
    dirs = run_dirs(args.runs)
    if not dirs:
        parser.error('no run with both uncertainty_measures.pkl and validation_generations.pkl found')
    # Reuse hand labels already in any run's labels.csv.
    existing = [os.path.join(d, 'labels.csv') for d in dirs if os.path.exists(os.path.join(d, 'labels.csv'))]
    human = load_human(existing + list(args.human))
    for d in dirs:
        rows = relabel_run(d, tqa, human)
        n = len(rows)
        n_h = sum(r['source'] == 'human' for r in rows)
        changed = sum(r['old_label'] != r['new_label'] for r in rows)
        acc_old = sum(r['old_label'] for r in rows) / n
        acc_new = sum(r['new_label'] for r in rows) / n
        print(f'{d}\n  {n} answers: {n_h} hand-labelled, {n - n_h} by dataset rule; '
              f'{changed} labels changed; accuracy {acc_old:.2f} -> {acc_new:.2f}')
        if n_h:
            hr = [r for r in rows if r['source'] == 'human']
            ev = [label_answer(r['model_answer'], *tqa.get(r['id'], ([], [])))['label'] for r in hr]
            agree_rule = sum(e == r['new_label'] for e, r in zip(ev, hr)) / n_h
            agree_old = sum(r['old_label'] == r['new_label'] for r in hr) / n_h
            print(f'  On hand-labelled rows, agreement with you: labels stored by the run {agree_old:.2f}, '
                  f'dataset rule {agree_rule:.2f}')
        print(f'  Wrote {RELABELED_FILE} and labels.csv')


if __name__ == '__main__':
    main()
