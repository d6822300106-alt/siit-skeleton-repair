"""Fold-9 TRAIN-only statistics; verify the train-only repair mask; select clean windows."""
import json
import numpy as np
from qr_lib import DATA, SPLIT, mmap_member, cues, RULES, gate

raw = mmap_member(str(DATA), 'X_raw')
train = np.sort(np.load(SPLIT)['train_idx']).astype(np.int64)
V = raw.shape[2]
vel = np.empty((len(train), 40, V), np.float32); jerk = vel.copy(); bone = vel.copy()
for lo in range(0, len(train), 2048):
    ix = train[lo:lo + 2048]; vel[lo:lo + len(ix)], jerk[lo:lo + len(ix)], bone[lo:lo + len(ix)] = cues(raw[ix])
stats = {}
for name, m in (('vel', vel), ('jerk', jerk)):
    med, mad = np.empty(V), np.empty(V)
    for j in range(V):
        v = m[:, :, j].ravel(); v = v[np.isfinite(v)]; med[j] = np.median(v); mad[j] = np.median(np.abs(v - med[j]))
    stats[name + '_median'], stats[name + '_mad'] = med.tolist(), mad.tolist()
with np.errstate(invalid='ignore'):
    cv = .6745 * (vel - np.array(stats['vel_median'])) / (np.array(stats['vel_mad']) + 1e-12) > 5
    cj = .6745 * (jerk - np.array(stats['jerk_median'])) / (np.array(stats['jerk_mad']) + 1e-12) > 5
cb = bone > .2
rows = []
for name, rule in RULES.items():
    m = rule(cv, cj, cb); g = gate(m)
    rows.append(dict(rule=name, flagged_points=int(m.sum()), flagged_point_pct=100 * float(m.mean()),
                     selected_windows=int(g.sum()), selected_window_pct=100 * float(g.mean()), repaired_points=int(m[g].sum())))
proposed = RULES['2 of 3 (proposed)'](cv, cj, cb); g = gate(proposed)
print('proposed: windows', int(g.sum()), 'points', int(proposed[g].sum()), '(expected 2543 / 137613)')
clean = train[~proposed.any((1, 2))]
np.save('clean_train_idx.npy', clean)
json.dump(dict(stats=stats, train_windows=len(train), clean_windows=len(clean), real_data_rules=rows), open('step1_stats.json', 'w'), indent=1)
for r in rows: print(r)
print('clean windows (no 2-of-3 flags):', len(clean))
