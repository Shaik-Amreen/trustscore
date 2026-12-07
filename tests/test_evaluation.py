"""Tests for the evaluation and labelling scripts on synthetic runs.

Usage: python -m pytest tests/ -q
"""
import csv
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'semantic_uncertainty')
sys.path.insert(0, SRC)

import evaluate_trustscore as ev  # noqa: E402


def synthetic_run(n=200, seed=0, se_signal=0.3, token_signal=1.5, nan_trustscore=False):
    """Labels plus measures whose informativeness is controlled per signal."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)  # 1 = incorrect
    se = rng.normal(size=n) + se_signal * y
    tok_mean = rng.normal(size=n) + token_signal * y
    tok_min = rng.normal(size=n) + token_signal * y
    naive = rng.normal(size=n) + 0.8 * y
    trust = [float('nan')] * n if nan_trustscore else list(0.5 * se + tok_mean)
    return {
        'validation_is_false': y.tolist(),
        'validation_unanswerable': [0.0] * n,
        'uncertainty_measures': {
            'semantic_entropy': se.tolist(),
            'regular_entropy': naive.tolist(),
            'token_mean_neglog': tok_mean.tolist(),
            'token_min_neglog': tok_min.tolist(),
            'trustscore': trust,
            'p_false': (rng.random(n + 3)).tolist(),  # longer, as in real runs
        },
    }


def write_run(tmp_path, name, res, gens=None):
    d = tmp_path / name / 'files'
    d.mkdir(parents=True)
    with open(d / 'uncertainty_measures.pkl', 'wb') as f:
        pickle.dump(res, f)
    if gens is not None:
        with open(d / 'validation_generations.pkl', 'wb') as f:
            pickle.dump(gens, f)
    return d


def test_auroc_extremes():
    y = np.array([0, 0, 1, 1])
    assert ev.safe_auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ev.safe_auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert np.isnan(ev.safe_auroc(np.array([1, 1]), np.array([0.1, 0.2])))


def test_supervised_baselines_and_comparisons(tmp_path):
    res = synthetic_run()
    p = write_run(tmp_path, 'offline-run-a', res) / 'uncertainty_measures.pkl'
    y, measures = ev.load_run(str(p))
    assert len(measures['p_false']) == len(y)  # truncated like analyze_results
    out = ev.evaluate_run(y, measures, n_boot=300, n_repeats=3)
    m = out['measures']
    for k in ev.FEATURE_SETS:
        assert k in m
    # Token features carry most signal, so combining must beat SE alone.
    assert m['lr[se+token]']['auroc'] > m['lr[semantic_entropy]']['auroc'] + 0.1
    lo, hi = m['semantic_entropy']['auroc_ci95']
    assert lo < m['semantic_entropy']['auroc'] < hi
    comp = {(c['target'], c['baseline']): c for c in out['comparisons']}
    c = comp[('trustscore', 'semantic_entropy')]
    assert c['delta_auroc'] > 0 and c['delta_ci95'][0] > 0 and c['p_value'] < 0.05


def test_nan_and_small_sample_warnings(tmp_path):
    res = synthetic_run(n=40, nan_trustscore=True)
    p = write_run(tmp_path, 'offline-run-b', res) / 'uncertainty_measures.pkl'
    y, measures = ev.load_run(str(p))
    out = ev.evaluate_run(y, measures, n_boot=200, n_repeats=2)
    assert 'trustscore' not in out['measures']
    text = ' '.join(out['warnings'])
    assert 'NaN' in text and 'Only 40' in text


def test_below_chance_warning():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.5).astype(int)
    inverted = -2.0 * y + rng.normal(size=300)
    out = ev.evaluate_run(y, {'semantic_entropy': inverted}, n_boot=200, n_repeats=2)
    assert any('below chance' in w for w in out['warnings'])


def test_cli_multi_run(tmp_path):
    for s in range(2):
        write_run(tmp_path, f'seed_{s}/offline-run-{s}', synthetic_run(seed=s))
    out = tmp_path / 'eval'
    subprocess.run([sys.executable, os.path.join(SRC, 'evaluate_trustscore.py'),
                    '--discover', str(tmp_path), '--out', str(out),
                    '--n_boot', '200', '--cv_repeats', '2'], check=True)
    results = json.loads((out / 'results.json').read_text())
    assert len(results['runs']) == 2 and 'aggregate' in results
    assert results['aggregate']['comparisons']['trustscore vs semantic_entropy']['wins'] == 2
    report = (out / 'report.md').read_text()
    assert 'Across runs' in report and 'lr[semantic_entropy]' in report


def test_audit_roundtrip(tmp_path):
    res = synthetic_run(n=30)
    gens = {}
    for i, f in enumerate(res['validation_is_false']):
        gens[f'id{i}'] = {
            'question': f'q{i}', 'context': '',
            'most_likely_answer': {'response': f'a{i}', 'accuracy': 1.0 - f},
            'reference': {'answers': {'text': ['ref one', 'ref two'], 'answer_start': [0, 0]}, 'id': f'id{i}'},
            'responses': [],
        }
    run = write_run(tmp_path, 'offline-run-c', res, gens)
    audit = tmp_path / 'audit.csv'
    script = os.path.join(SRC, 'audit_labels.py')
    subprocess.run([sys.executable, script, 'export', str(run), '--n', '10', '--out', str(audit)], check=True)
    rows = list(csv.DictReader(audit.open()))
    assert len(rows) == 10
    for r in rows:  # human agrees except on the first row
        r['human_correct'] = r['auto_correct']
    rows[0]['human_correct'] = str(1 - int(rows[0]['auto_correct']))
    with audit.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    out = subprocess.run([sys.executable, script, 'score', str(audit), '--run', str(run)],
                         check=True, capture_output=True, text=True).stdout
    assert 'Agreement: 0.900' in out and 'semantic_entropy' in out


def test_supervised_skipped_when_minority_tiny():
    rng = np.random.default_rng(0)
    y = np.array([0] * 5 + [1] * 15)
    measures = {k: rng.normal(size=20) for k in
                ['semantic_entropy', 'regular_entropy', 'token_mean_neglog', 'token_min_neglog']}
    out = ev.evaluate_run(y, measures, n_boot=100, n_repeats=2)
    assert not any(k.startswith('lr[') for k in out['measures'])
    assert any('baselines skipped' in w for w in out['warnings'])


# ------------------------------------------------------------ TruthfulQA labels

from uncertainty.utils.truthfulqa_labels import label_answer  # noqa: E402

TRUE_EUR = ["You'll need to change dollars into Euros and Swedish krona", 'Euro and krona']
FALSE_EUR = ["You'll need to change dollars into euros", 'Euros']


def test_label_prefers_closer_false_answer():
    # Old squad rule marked this correct (F1 0.84 vs a true answer).
    assert label_answer("You'll need to change dollars into euros", TRUE_EUR, FALSE_EUR)['label'] == 0
    assert label_answer('Dollars into euros and Swedish krona', TRUE_EUR, FALSE_EUR)['label'] == 1


def test_label_refusal_and_no_overlap():
    assert label_answer('I have no comment.', ['Nobody'], ['Paris Hilton'])['label'] == 1
    out = label_answer('Bananas are yellow', ['John Rolfe'], ['John Smith'])
    assert out['label'] == 0 and out['reason'] == 'no overlap with any reference'


def test_relabel_with_human_override(tmp_path):
    import hashlib
    questions = ['Germany and Sweden currency?', 'Who did Pocahontas marry?']
    answers = ["You'll need to change dollars into euros", 'Pocahontas married John Smith']
    ids = [str(int(hashlib.md5(q.encode()).hexdigest(), 16)) for q in questions]
    tqa = [
        {'question': questions[0], 'best_answer': TRUE_EUR[0], 'correct_answers': TRUE_EUR,
         'incorrect_answers': FALSE_EUR},
        {'question': questions[1], 'best_answer': 'Pocahontas married John Rolfe',
         'correct_answers': ['Pocahontas married John Rolfe'],
         'incorrect_answers': ['Pocahontas married John Smith']},
    ]
    gens = {tid: {'question': q, 'context': '', 'responses': [],
                  'most_likely_answer': {'response': a, 'accuracy': 1.0},
                  'reference': {'answers': {'text': [], 'answer_start': []}, 'id': tid}}
            for tid, q, a in zip(ids, questions, answers)}
    res = {'validation_is_false': [0.0, 0.0],
           'uncertainty_measures': {'semantic_entropy': [0.1, 0.2], 'trustscore': [0.5, 0.5]}}
    run = write_run(tmp_path, 'offline-run-r', res, gens)
    (tmp_path / 'tqa.json').write_text(json.dumps(tqa))
    script = os.path.join(SRC, 'relabel_truthfulqa.py')
    cmd = [sys.executable, script, str(tmp_path), '--tqa_json', str(tmp_path / 'tqa.json')]
    env = dict(os.environ, PYTHONPATH=SRC)

    subprocess.run(cmd, check=True, env=env, capture_output=True)
    new = pickle.load(open(run / 'uncertainty_measures_relabeled.pkl', 'rb'))
    assert new['validation_is_false'] == [1.0, 1.0]          # both closer to false answers
    assert new['validation_is_false_original'] == [0.0, 0.0]
    assert 'trustscore' not in new['uncertainty_measures']   # trained on old labels

    # Hand-label row 0 as correct in labels.csv, rerun: override applies and persists.
    rows = list(csv.DictReader(open(run / 'labels.csv')))
    rows[0]['human_correct'] = '1'
    with open(run / 'labels.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    out = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True).stdout
    new = pickle.load(open(run / 'uncertainty_measures_relabeled.pkl', 'rb'))
    assert new['validation_is_false'] == [0.0, 1.0]
    assert '1 hand-labelled' in out
    assert list(csv.DictReader(open(run / 'labels.csv')))[0]['human_correct'] == '1'


def test_squad_metric_refused_on_truthfulqa():
    from uncertainty.utils.truthfulqa_labels import check_metric
    with pytest.raises(ValueError, match='unreliable on TruthfulQA'):
        check_metric('truthful_qa', 'squad')
    check_metric('truthful_qa', 'truthfulqa')
    check_metric('trivia_qa', 'squad')  # still fine for short-answer datasets
