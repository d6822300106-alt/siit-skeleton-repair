"""Robustness: the same injections into a random sample of ordinary (not gate-selected) TRAIN windows.
Only flags that appear after injection count as detections."""
import json
import numpy as np, pandas as pd
import step2_synthetic as s2
from qr_lib import DATA, SPLIT, mmap_member, cue_flags, RULES, gate

raw = mmap_member(str(DATA), 'X_raw'); train = np.sort(np.load(SPLIT)['train_idx'])
rng = np.random.default_rng(7)
pick = np.sort(rng.choice(train, 4000, replace=False))
X = np.asarray(raw[pick], np.float32)
b0 = cue_flags(X, s2.S); keep = ~gate(RULES['2 of 3 (proposed)'](*b0))
s2.X, s2.n = X[keep], int(keep.sum()); b0 = tuple(c[keep] for c in b0)
rows = []
for kind in ['spike (1 frame)', 'jitter (3 frames)', 'limb jitter (4 joints x 12 frames)', 'offset (5 frames)']:
    for A in (0.10, 0.20, 0.30):
        Y, G = s2.inject(kind, A); c1 = cue_flags(Y, s2.S)
        for name, rule in RULES.items():
            P = rule(*c1) & ~rule(*b0); tp_p, tp_g = s2.near(P, G)
            rows.append(dict(kind=kind, A=A, rule=name, recall_pm1=100 * tp_g.sum() / G.sum(), precision_pm1=100 * tp_p.sum() / max(P.sum(), 1),
                             preexisting_flags_per_window=rule(*b0).sum((1, 2)).mean()))
res = pd.DataFrame(rows); res.to_csv('synthetic_typical_windows.csv', index=False)
print(s2.n, 'ordinary windows')
print(res[res.A == 0.2].pivot_table(index='rule', columns='kind', values=['recall_pm1', 'precision_pm1']).round(1).to_string())
print(res.groupby('rule').preexisting_flags_per_window.first().round(2).to_string())
