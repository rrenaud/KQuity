#!/usr/bin/env python3
"""Leaves x trees sweep per training selection, with kq train (Rust). Resumable.

Models and metrics: temporal_quality/models/<sel>_<L>l_<T>t_s<seed>.{mdl,json}
    python temporal_quality/capacity_sweep.py
"""
import itertools, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
KQ = os.path.join(ROOT, 'kq-rs/target/release/kq')
HOLD = os.path.join(ROOT, 'late_tournament_games/encoded/all_games.bin')
SELS = ['own_60k', 'b05tow1_60k', 'b05_120k', 'own_180k', 'qf_old_180k']
CONFIGS = [(L, T) for L in (15, 31, 63, 100) for T in (100, 200, 400)] + [(100, 50), (200, 100)]
SEEDS = [0, 1, 2]
jobs = list(itertools.product(SELS, CONFIGS, SEEDS))
prog = os.environ.get('CW_JOB_PROGRESS')
os.makedirs(os.path.join(HERE, 'models'), exist_ok=True)
for i, (sel, (L, T), s) in enumerate(jobs):
    base = os.path.join(HERE, 'models', f'{sel}_{L}l_{T}t_s{s}')
    if not os.path.exists(base + '.json'):
        subprocess.run([KQ, 'train', '--bin', os.path.join(HERE, f'cache/sel_{sel}.bin'), '--drop', '0.9',
                        '--seed', str(s), '--symmetry-augment', '--holdout', HOLD, '--leaves', str(L),
                        '--trees', str(T), '--threads', '16', '--out', base + '.mdl',
                        '--metrics-json', base + '.json'], check=True, stdout=subprocess.DEVNULL)
    ll = json.load(open(base + '.json'))['metrics']['standard']['log_loss']
    print(f'{sel:>12} {L:>3}l {T:>3}t s{s}: {ll:.5f}', flush=True)
    if prog:
        with open(prog, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': i + 1, 'total': len(jobs), 'msg': f'{sel} {L}x{T} s{s} {ll:.5f}'}) + '\n')
