"""Synthetic corruption: inject known artifacts into clean Fold-9 TRAIN windows, then
measure detection (per cue rule) and repair (training-time interpolation)."""
import json
import numpy as np, pandas as pd
from qr_lib import DATA, mmap_member, cue_flags, RULES, gate, repair

S = json.load(open('step1_stats.json'))['stats']; S = {k: np.array(v) for k, v in S.items()}
raw = mmap_member(str(DATA), 'X_raw'); hip = mmap_member(str(DATA), 'X_hip')
clean_idx = np.load('clean_train_idx.npy')
X = np.asarray(raw[clean_idx], np.float32)
assert np.abs(np.asarray(hip[clean_idx[:200]], np.float32) - (X[:200] - X[:200, :, :1])).max() < 1e-5
n, T, V, _ = X.shape
rng = np.random.default_rng(20261115)
LEGS = ([12, 13, 14, 15], [16, 17, 18, 19]); ARMS = ([5, 6, 7], [9, 10, 11])

def unit(k):
    u = rng.normal(size=(k, 3)); return u / np.linalg.norm(u, axis=1, keepdims=True)

def inject(kind, A):
    Y = X.copy(); G = np.zeros((n, T, V), bool)
    for i in range(n):
        if kind == 'spike (1 frame)':
            j, t = rng.integers(1, V), rng.integers(3, T - 3); Y[i, t, j] += A * unit(1)[0]; G[i, t, j] = True
        elif kind == 'jitter (3 frames)':
            j, t = rng.integers(1, V), rng.integers(3, T - 5); Y[i, t:t + 3, j] += A * unit(3); G[i, t:t + 3, j] = True
        elif kind == 'offset (5 frames)':
            j, t = rng.integers(1, V), rng.integers(3, T - 7); Y[i, t:t + 5, j] += A * unit(1)[0]; G[i, t:t + 5, j] = True
        elif kind == 'limb jitter (4 joints x 12 frames)':
            js, t = LEGS[rng.integers(2)], rng.integers(3, T - 14)
            for j in js: Y[i, t:t + 12, j] += A * unit(12)
            G[i, t:t + 12, js] = True
        elif kind == 'limb offset (4 joints x 12 frames)':
            js, t = LEGS[rng.integers(2)], rng.integers(3, T - 14); Y[i, t:t + 12, js] += A * unit(1)[0]; G[i, t:t + 12, js] = True
        elif kind == 'left-right leg swap (8 frames)':
            t = rng.integers(3, T - 10); a, b = [13, 14, 15], [17, 18, 19]
            Y[i, t:t + 8, a], Y[i, t:t + 8, b] = X[i, t:t + 8, b], X[i, t:t + 8, a]; G[i, t:t + 8, a + b] = True
    return Y, G

def near(P, G):
    """Positions of P within one frame of G at the same joint, and G hit by P within one frame."""
    dil = lambda M: M | np.roll(M, 1, 1) & ~np.eye(1, T, 0, dtype=bool).reshape(1, T, 1) | np.roll(M, -1, 1) & ~np.eye(1, T, T - 1, dtype=bool).reshape(1, T, 1)
    return P & dil(G), G & dil(P)

if __name__ == "__main__":
    base = dict(zip(('v', 'j', 'b'), cue_flags(X, S)))
    rows = []
    for name, rule in RULES.items():
        m = rule(base['v'], base['j'], base['b'])
        rows.append(dict(kind='none (clean windows)', A=0.0, rule=name, flagged_per_window=m.sum((1, 2)).mean(), window_selected_pct=100 * gate(m).mean()))
    KINDS = ['spike (1 frame)', 'jitter (3 frames)', 'offset (5 frames)', 'limb jitter (4 joints x 12 frames)',
             'limb offset (4 joints x 12 frames)', 'left-right leg swap (8 frames)']
    clean_rel = X - X[:, :, :1]
    for kind in KINDS:
        for A in ((0.05, 0.10, 0.20, 0.30) if 'swap' not in kind else (np.nan,)):
            Y, G = inject(kind, A); v, j, b = cue_flags(Y, S); rel = Y - Y[:, :, :1]
            err_before = np.linalg.norm(rel - clean_rel, axis=-1)
            for name, rule in RULES.items():
                P = rule(v, j, b); tp_p, tp_g = near(P, G); sel = gate(P)
                fixed = repair(rel, P); err_after = np.linalg.norm(fixed - clean_rel, axis=-1)
                fixed_g = repair(rel, P & sel[:, None, None]); err_after_g = np.linalg.norm(fixed_g - clean_rel, axis=-1)
                rows.append(dict(kind=kind, A=A, rule=name,
                                 precision=100 * (P & G).sum() / max(P.sum(), 1), recall=100 * (P & G).sum() / G.sum(),
                                 precision_pm1=100 * tp_p.sum() / max(P.sum(), 1), recall_pm1=100 * tp_g.sum() / G.sum(),
                                 flagged_per_window=P.sum((1, 2)).mean(), window_selected_pct=100 * sel.mean(),
                                 err_before=err_before[G].mean(), err_after_no_gate=err_after[G].mean(), err_after_with_gate=err_after_g[G].mean(),
                                 collateral_shift_no_gate=err_after[~G].mean() * V * T * n / max((~G).sum(), 1) if False else np.abs(err_after - err_before)[~G].sum() / max((P & ~G).sum(), 1)))
    res = pd.DataFrame(rows); res.to_csv('synthetic_results.csv', index=False)
    print(len(clean_idx), 'clean windows;', len(res), 'rows')
