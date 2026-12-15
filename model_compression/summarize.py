#!/usr/bin/env python3
"""Mean ± std across seeds for every variant in results_seed*.json (markdown)."""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, 'results_seed*.json')))]
    teacher_ll = np.mean([r['teacher']['tour_logloss'] for r in runs])
    by = {}
    for r in runs:
        for x in r['results']:
            by.setdefault(x['label'], []).append(x)
    print(f'{len(runs)} seeds; teacher tournament log-loss {teacher_ll:.5f}\n')
    print('| variant | LZMA bytes | AC est. bytes | unique nodes | KL eval | KL tour | p99 abs dp (eval) | tour log-loss Δ |')
    print('|---|---|---|---|---|---|---|---|')
    for label, xs in by.items():
        g = lambda k: np.array([x[k] for x in xs], dtype=float)
        kl = g('eval_kl_mean'); dll = g('tour_logloss') - teacher_ll
        print(f"| {label} | {g('lzma_bytes').mean():,.0f} | {g('ac_est_bytes').mean():,.0f} | "
              f"{g('n_unique_nodes').mean():,.0f} | {kl.mean():.2e} ± {kl.std():.1e} | "
              f"{g('tour_kl_mean').mean():.2e} | {g('eval_dp_p99').mean():.4f} | "
              f"{dll.mean():+.5f} ± {dll.std():.5f} |")


if __name__ == '__main__':
    main()
