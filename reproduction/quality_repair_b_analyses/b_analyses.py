"""B1-B8 CPU analyses on Fold-9 TRAIN windows with the Fold-9 train-only statistics (step1_stats.json).
Outputs: b_results.json (all numbers), b_log.txt. Reuses qr_lib/step2_synthetic from ../quality_repair_synthetic."""
import json, os, sys, time
import numpy as np
SYN = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'quality_repair_synthetic'))
OUTD = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SYN)
from qr_lib import DATA, SPLIT, mmap_member, cues, EDGES, repair
R = {}
def save():
    json.dump(R, open(os.path.join(OUTD, 'b_results.json'), 'w'), indent=1, default=float)
def log(*a):
    print(*a, flush=True)

T0 = time.time()
S = json.load(open(os.path.join(SYN, 'step1_stats.json')))['stats']; S = {k: np.array(v, np.float32) for k, v in S.items()}
raw = mmap_member(str(DATA), 'X_raw'); hipm = mmap_member(str(DATA), 'X_hip')
sp = np.load(SPLIT); train = np.sort(sp['train_idx']).astype(np.int64)
order = np.argsort(sp['train_idx']); subj_sorted = sp['train_subject_id'][order]
N, T, V = len(train), 40, 20
CH = 2048
# ---------- B8 timing + cue arrays ----------
t = time.time(); X = np.empty((N, T, V, 3), np.float32)
for lo in range(0, N, CH): X[lo:lo + CH] = raw[train[lo:lo + CH]]
t_load = time.time() - t
t = time.time(); vel = np.empty((N, T, V), np.float32); jerk = vel.copy(); bone = vel.copy()
for lo in range(0, N, CH): vel[lo:lo + CH], jerk[lo:lo + CH], bone[lo:lo + CH] = cues(X[lo:lo + CH])
t_cues = time.time() - t
t = time.time(); med = {}; 
for name, m in (('vel', vel), ('jerk', jerk)):
    md, mad = np.empty(V, np.float32), np.empty(V, np.float32)
    for j in range(V):
        v = m[:, :, j].ravel(); v = v[np.isfinite(v)]; md[j] = np.median(v); mad[j] = np.median(np.abs(v - md[j]))
    med[name] = (md, mad)
t_stats = time.time() - t
assert np.allclose(med['vel'][0], S['vel_median'], atol=1e-4) and np.allclose(med['jerk'][1], S['jerk_mad'], rtol=1e-4)
t = time.time()
with np.errstate(invalid='ignore'):
    zv = .6745 * (vel - S['vel_median']) / (S['vel_mad'] + 1e-12); zj = .6745 * (jerk - S['jerk_median']) / (S['jerk_mad'] + 1e-12)
zv = np.nan_to_num(zv, nan=-1e9, posinf=1e9); zj = np.nan_to_num(zj, nan=-1e9, posinf=1e9); del vel, jerk
M = ((zv > 5).astype('u1') + (zj > 5) + (bone > .2)) >= 2
r = M.reshape(N, -1).mean(1); sel = r > .05
t_mask = time.time() - t
assert sel.sum() == 2543 and M[sel].sum() == 137613, (sel.sum(), M[sel].sum())
idx_sel = np.where(sel)[0]
H = np.empty((len(idx_sel), T, V, 3), np.float32)
for k in range(0, len(idx_sel), CH): H[k:k + CH] = hipm[train[idx_sel[k:k + CH]]]
assert np.abs(H[:50] - (X[idx_sel[:50]] - X[idx_sel[:50], :, :1])).max() < 1e-5
Ms = M[idx_sel]
t = time.time(); Hrep = repair(H, Ms); t_interp = time.time() - t
R['B8_timing_seconds'] = dict(windows=N, load_from_npz=t_load, cues=t_cues, median_mad=t_stats, mask_and_gate=t_mask,
                              interpolate_selected=t_interp, selected_windows=int(sel.sum()), cpu='Linux VM on the Mac, 4 vCPU, numpy ' + np.__version__)
log('B8', R['B8_timing_seconds']); save()

# ---------- B4 joint distribution and coverage ----------
NAMES = ['HipCenter', 'Spine', 'ShoulderCenter', 'Head', 'ShoulderLeft', 'ElbowLeft', 'WristLeft', 'HandLeft', 'ShoulderRight',
         'ElbowRight', 'WristRight', 'HandRight', 'HipLeft', 'KneeLeft', 'AnkleLeft', 'FootLeft', 'HipRight', 'KneeRight', 'AnkleRight', 'FootRight']
REG = {'trunk/head': [0, 1, 2, 3], 'arms': list(range(4, 12)), 'legs': list(range(12, 20))}
rep_j = Ms.sum((0, 1)); flag_j = M.sum((0, 1))
R['B4'] = dict(repaired_points_total=int(rep_j.sum()), flagged_points_total=int(flag_j.sum()),
               repaired_share_by_joint={NAMES[j]: 100 * rep_j[j] / rep_j.sum() for j in range(V)},
               flagged_rate_by_joint_pct={NAMES[j]: 100 * flag_j[j] / (N * T) for j in range(V)},
               repaired_share_by_region={k: 100 * rep_j[v].sum() / rep_j.sum() for k, v in REG.items()},
               flagged_share_by_region={k: 100 * flag_j[v].sum() / flag_j.sum() for k, v in REG.items()})
per_win = Ms.reshape(len(Ms), -1).sum(1)
R['B4']['repaired_points_per_selected_window'] = dict(mean=per_win.mean(), median=float(np.median(per_win)), p90=float(np.percentile(per_win, 90)), max=int(per_win.max()))
us, inv = np.unique(subj_sorted, return_inverse=True)
win_s = np.bincount(inv); sel_s = np.bincount(inv, weights=sel)
frac = 100 * sel_s / win_s
R['B4']['subjects'] = dict(n=int(len(us)), subjects_with_any_repair=int((sel_s > 0).sum()),
                           repaired_window_pct_per_subject=dict(median=float(np.median(frac)), p10=float(np.percentile(frac, 10)), p90=float(np.percentile(frac, 90)), max=float(frac.max())),
                           share_of_repaired_windows_from_top10pct_subjects=float(100 * np.sort(sel_s)[::-1][:max(1, len(us) // 10)].sum() / sel_s.sum()))
log('B4 done'); save()

# ---------- B5 runs, boundary, unrepaired ----------
runs = []; boundary_end = 0; boundary_start = 0; unrepaired_joint = 0; joints_with_flags = 0
for w in range(len(Ms)):
    for j in range(V):
        m = Ms[w, :, j]
        if not m.any(): continue
        joints_with_flags += 1
        if (~m).sum() < 2: unrepaired_joint += 1; continue
        d = np.diff(np.concatenate([[0], m.astype(int), [0]])); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        for a, b in zip(st, en):
            runs.append(b - a); boundary_start += a == 0; boundary_end += b == T
runs = np.array(runs)
R['B5'] = dict(runs=int(len(runs)), run_length_mean=runs.mean(), run_length_median=float(np.median(runs)), run_length_p90=float(np.percentile(runs, 90)),
               run_length_max=int(runs.max()), run_length_hist={str(k): int((runs == k).sum()) for k in range(1, 6)}, runs_ge6=int((runs >= 6).sum()),
               runs_ge10=int((runs >= 10).sum()), boundary_runs_at_start=int(boundary_start), boundary_runs_at_end=int(boundary_end),
               boundary_points_at_end=int(sum(r_ for r_ in [0])), joints_with_flags=int(joints_with_flags), joints_left_unchanged_fewer_than_2_unflagged=int(unrepaired_joint),
               flag_frame_histogram_all_windows={str(t_): int(M[:, t_].sum()) for t_ in range(T)})
# points repaired by constant extrapolation (run ends at T)
ext = 0
for w in range(len(Ms)):
    for j in range(V):
        m = Ms[w, :, j]
        if m.any() and (~m).sum() >= 2 and m[-1]:
            k = T - 1
            while k >= 0 and m[k]: k -= 1
            ext += T - 1 - k
R['B5']['points_by_constant_extrapolation'] = int(ext); R['B5']['repaired_points'] = int(Ms.sum())
log('B5', {k: R['B5'][k] for k in ('runs', 'run_length_mean', 'boundary_runs_at_end', 'joints_left_unchanged_fewer_than_2_unflagged', 'points_by_constant_extrapolation')}); save()

# ---------- uniform random control with same per-window counts (non-root) ----------
rng = np.random.default_rng(20261127)
slots = np.array([(t_, j) for t_ in range(T) for j in range(1, V)])
Mr = np.zeros_like(Ms)
for w, k in enumerate(per_win):
    ch = slots[rng.choice(len(slots), int(k), replace=False)]; Mr[w, ch[:, 0], ch[:, 1]] = True
Hrnd = repair(H, Mr)

# ---------- B1 anatomical consistency ----------
LEG_EDGES = {'thigh': [(12, 13), (16, 17)], 'shank': [(13, 14), (17, 18)]}
def bone_dev(Y):
    L = np.stack([np.linalg.norm(Y[:, :, u] - Y[:, :, w_], axis=-1) for u, w_ in EDGES], -1)
    md = np.median(L, axis=1, keepdims=True); dev = np.abs(L - md) / (md + 1e-12)
    D = np.zeros(Y.shape[:3], np.float32)
    for e, (u, w_) in enumerate(EDGES):
        for j in (u, w_): D[:, :, j] = np.maximum(D[:, :, j], dev[:, :, e])
    return dev, D
def knee(Y):
    out = []
    for h, k, a in ((12, 13, 14), (16, 17, 18)):
        u = Y[:, :, h] - Y[:, :, k]; v = Y[:, :, a] - Y[:, :, k]
        c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
        out.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return np.stack(out, -1)
dev0, D0 = bone_dev(H); kn0 = knee(H)
B1 = {}
for tag, Y, Mm in (('QA', Hrep, Ms), ('uniform_random', Hrnd, Mr)):
    dev1, D1 = bone_dev(Y); kn1 = knee(Y)
    d0, d1 = D0[Mm], D1[Mm]
    nb = np.zeros_like(Mm)
    for u, w_ in EDGES: nb[:, :, u] |= Mm[:, :, w_]; nb[:, :, w_] |= Mm[:, :, u]
    nb &= ~Mm
    legidx = [EDGES.index(e) if e in EDGES else EDGES.index(e[::-1]) for e in LEG_EDGES['thigh'] + LEG_EDGES['shank']]
    B1[tag] = dict(repaired_points=int(Mm.sum()),
                   D_at_repaired_mean_before=float(d0.mean()), D_at_repaired_mean_after=float(d1.mean()),
                   D_at_repaired_median_before=float(np.median(d0)), D_at_repaired_median_after=float(np.median(d1)),
                   pct_repaired_D_decreased=float(100 * (d1 < d0 - 1e-6).mean()), pct_repaired_D_increased=float(100 * (d1 > d0 + 1e-6).mean()),
                   pct_repaired_D_gt_0p2_before=float(100 * (d0 > .2).mean()), pct_repaired_D_gt_0p2_after=float(100 * (d1 > .2).mean()),
                   unflagged_neighbours=int(nb.sum()), pct_neighbours_D_increased_by_gt_0p05=float(100 * (D1[nb] > D0[nb] + .05).mean()),
                   pct_neighbours_D_decreased_by_gt_0p05=float(100 * (D1[nb] < D0[nb] - .05).mean()),
                   leg_segment_frames_dev_gt_0p2_pct_before=float(100 * (dev0[:, :, legidx] > .2).mean()), leg_segment_frames_dev_gt_0p2_pct_after=float(100 * (dev1[:, :, legidx] > .2).mean()),
                   knee_frames_lt90_pct_before=float(100 * (kn0 < 90).mean()), knee_frames_lt90_pct_after=float(100 * (kn1 < 90).mean()),
                   windows_with_knee_lt90_pct_before=float(100 * (kn0 < 90).any((1, 2)).mean()), windows_with_knee_lt90_pct_after=float(100 * (kn1 < 90).any((1, 2)).mean()))
R['B1'] = B1; log('B1', B1); save()

# ---------- B2 gait characteristics ----------
def angles(Y, triples):
    out = []
    for a, b, c in triples:
        u = Y[:, :, a] - Y[:, :, b]; v = Y[:, :, c] - Y[:, :, b]
        cc = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
        out.append(np.degrees(np.arccos(np.clip(cc, -1, 1))))
    return np.stack(out, -1)
TRI = {'knee_L': (12, 13, 14), 'knee_R': (16, 17, 18), 'elbow_L': (4, 5, 6), 'elbow_R': (8, 9, 10)}
def period(sig):
    s = sig - sig.mean(1, keepdims=True); out = np.full(len(s), np.nan)
    for i in range(len(s)):
        ac = np.correlate(s[i], s[i], 'full')[T - 1:]; ac = ac / (ac[0] + 1e-12)
        lags = np.arange(6, 31); k = lags[np.argmax(ac[6:31])]
        if ac[k] > 0.2: out[i] = k
    return out
def hf_share(Y, joints):
    P = np.abs(np.fft.rfft(Y[:, :, joints] - Y[:, :, joints].mean(1, keepdims=True), axis=1)) ** 2
    f = np.fft.rfftfreq(T, d=1 / 20); tot = P[:, 1:].sum((1, 2, 3)) + 1e-12
    return P[:, f > 4].sum((1, 2, 3)) / tot
A0 = angles(H, TRI.values()); sep0 = np.linalg.norm(H[:, :, 14] - H[:, :, 18], axis=-1); per0 = period(sep0)
B2 = {}
for tag, Y, Mm in (('QA', Hrep, Ms), ('uniform_random', Hrnd, Mr)):
    A1 = angles(Y, TRI.values()); dA = np.abs(A1 - A0)
    av0 = np.diff(A0, axis=1) * 20; av1 = np.diff(A1, axis=1) * 20
    sep1 = np.linalg.norm(Y[:, :, 14] - Y[:, :, 18], axis=-1); per1 = period(sep1); ok = np.isfinite(per0) & np.isfinite(per1)
    corr = np.array([[np.corrcoef(A0[i, :, k], A1[i, :, k])[0, 1] for k in range(4)] for i in range(len(Y))])
    sp0 = np.linalg.norm(np.diff(H, axis=1), axis=-1) * 20; sp1 = np.linalg.norm(np.diff(Y, axis=1), axis=-1) * 20
    hf0 = hf_share(H, [6, 10, 14, 18]); hf1 = hf_share(Y, [6, 10, 14, 18])
    B2[tag] = dict(angle_abs_change_deg_mean={k: float(dA[..., i].mean()) for i, k in enumerate(TRI)},
                   angle_abs_change_deg_p99={k: float(np.percentile(dA[..., i], 99)) for i, k in enumerate(TRI)},
                   angle_trajectory_corr_median={k: float(np.nanmedian(corr[:, i])) for i, k in enumerate(TRI)},
                   angular_velocity_rms_before={k: float(np.sqrt((av0[..., i] ** 2).mean())) for i, k in enumerate(TRI)},
                   angular_velocity_rms_after={k: float(np.sqrt((av1[..., i] ** 2).mean())) for i, k in enumerate(TRI)},
                   joint_speed_mean_before=float(sp0.mean()), joint_speed_mean_after=float(sp1.mean()),
                   joint_speed_p99_before=float(np.percentile(sp0, 99)), joint_speed_p99_after=float(np.percentile(sp1, 99)),
                   hf_power_share_gt4Hz_wrists_ankles_before=float(hf0.mean()), hf_power_share_gt4Hz_wrists_ankles_after=float(hf1.mean()),
                   stride_period_windows_defined=int(ok.sum()), stride_period_unchanged_pct=float(100 * (per0[ok] == per1[ok]).mean()),
                   stride_period_abs_change_frames_mean=float(np.abs(per0[ok] - per1[ok]).mean()), stride_period_median_frames_before=float(np.median(per0[ok])),
                   window_rms_coordinate_change=float(np.sqrt(((Y - H) ** 2).sum(-1).mean())))
R['B2'] = B2; log('B2', B2); save()
del Hrnd, Hrep

# ---------- B3 flags per frame; alternative reference frames ----------
cnt = M.sum(2)  # (N,T) flagged joints per frame
fl = cnt[cnt > 0]
pts_in_many = (cnt * (cnt >= 10)).sum() / cnt.sum()
hipv = np.full((N, T), np.nan, np.float32); hipv[:, 1:] = np.linalg.norm(np.diff(X[:, :, 0], axis=1), axis=-1) * 20
acc = np.diff(X[:, :, 0], n=2, axis=1) * 400; hipj = np.full((N, T), np.nan, np.float32); hipj[:, 2:-1] = np.linalg.norm(np.diff(acc, axis=1), axis=-1) * 20
def rz(a):
    v = a[np.isfinite(a)]; m = np.median(v); s = np.median(np.abs(v - m)); return .6745 * (a - m) / (s + 1e-12)
zhj = np.nan_to_num(rz(hipj), nan=-1e9)
many = cnt >= 10
B3 = dict(frames_with_any_flag=int((cnt > 0).sum()), flagged_joints_per_flagged_frame_hist={'1': int((fl == 1).sum()), '2': int((fl == 2).sum()), '3-5': int(((fl >= 3) & (fl <= 5)).sum()),
          '6-9': int(((fl >= 6) & (fl <= 9)).sum()), '10-19': int((fl >= 10).sum())}, pct_flagged_points_in_frames_with_ge10_joints=float(100 * pts_in_many),
          pct_selected_windows_containing_ge10_frame=float(100 * many[sel].any(1).mean()),
          hip_abs_jerk_z_gt5_pct_in_ge10_frames=float(100 * (zhj[many] > 5).mean()), hip_abs_jerk_z_gt5_pct_all_frames=float(100 * (zhj > 5).mean()))
log('B3a', B3)
PAR = {1: 0, 2: 1, 3: 2, 4: 2, 5: 4, 6: 5, 7: 6, 8: 2, 9: 8, 10: 9, 11: 10, 12: 0, 13: 12, 14: 13, 15: 14, 16: 0, 17: 16, 18: 17, 19: 18}
def vj(Y):
    n = len(Y); v = np.full((n, T, V), np.nan, np.float32); jj = v.copy()
    v[:, 1:] = np.linalg.norm(np.diff(Y, axis=1), axis=-1) * 20
    a = np.diff(Y, n=2, axis=1) * 400; jj[:, 2:-1] = np.linalg.norm(np.diff(a, axis=1), axis=-1) * 20
    return v, jj
def mask_from(rep_fn):
    cnt_ = (bone > .2).astype('u1')
    for which in (0, 1):
        m = np.empty((N, T, V), np.float32)
        for lo in range(0, N, CH): m[lo:lo + CH] = vj(rep_fn(X[lo:lo + CH]))[which]
        for j in range(V):
            col = m[:, :, j]; f = col[np.isfinite(col)]
            md = np.median(f) if len(f) else 0.0; s_ = np.median(np.abs(f - md)) if len(f) else 0.0
            if s_ == 0: continue
            with np.errstate(invalid='ignore'):
                cnt_[:, :, j] += (.6745 * (col - md) / s_ > 5)
            del f
        del m
    return cnt_ >= 2
def bonevec(Y):
    B = np.zeros_like(Y)
    for c, p in PAR.items(): B[:, :, c] = Y[:, :, c] - Y[:, :, p]
    return B
for tag, fn in (('absolute', lambda Y: Y), ('bone_vector', bonevec)):
    Mx = mask_from(fn); sx = Mx.reshape(N, -1).mean(1) > .05
    inter = (Mx & M).sum(); uni = (Mx | M).sum(); cx = Mx.sum(2)
    B3[tag] = dict(flagged_point_pct=float(100 * Mx.mean()), point_jaccard_vs_hip_relative=float(inter / uni), gated_windows=int(sx.sum()),
                   window_jaccard_vs_hip_relative=float((sx & sel).sum() / (sx | sel).sum()), hipcenter_flagged_points=int(Mx[:, :, 0].sum()),
                   pct_flagged_points_in_frames_with_ge10_joints=float(100 * (cx * (cx >= 10)).sum() / max(cx.sum(), 1)))
    log('B3', tag, B3[tag]); del Mx
R['B3'] = B3; save()

# ---------- B6 threshold sensitivity ----------
B6 = {}
os.chdir(SYN); import step2_synthetic as s2; os.chdir(OUTD)
from qr_lib import cues as _c
def flags_th(Y, zt, bt):
    v, j, b = _c(Y)
    with np.errstate(invalid='ignore'):
        a = .6745 * (v - S['vel_median']) / (S['vel_mad'] + 1e-12) > zt; c = .6745 * (j - S['jerk_median']) / (S['jerk_mad'] + 1e-12) > zt
    return (a.astype('u1') + c + (b > bt)) >= 2
KINDS = ['spike (1 frame)', 'jitter (3 frames)', 'limb jitter (4 joints x 12 frames)', 'offset (5 frames)']
INJ = {k: s2.inject(k, 0.20) for k in KINDS}
for zt in (4, 5, 6):
    for bt in (0.15, 0.20, 0.30):
        Mt = ((zv > zt).astype('u1') + (zj > zt) + (bone > bt)) >= 2; st = Mt.reshape(N, -1).mean(1) > .05
        row = dict(real_flagged_point_pct=float(100 * Mt.mean()), real_gated_windows=int(st.sum()), real_gated_window_pct=float(100 * st.mean()),
                   real_repaired_points=int(Mt[st].sum()), clean_windows_flags_per_window=float(flags_th(s2.X, zt, bt).sum((1, 2)).mean()))
        for k, (Y, G) in INJ.items():
            P = flags_th(Y, zt, bt); tp_p, tp_g = s2.near(P, G)
            row[k] = dict(precision_pm1=float(100 * tp_p.sum() / max(P.sum(), 1)), recall_pm1=float(100 * tp_g.sum() / G.sum()), gated_pct=float(100 * (P.reshape(len(P), -1).mean(1) > .05).mean()))
        B6[f'z>{zt}, bone>{bt}'] = row; log('B6', zt, bt, row['real_flagged_point_pct'], row['real_gated_windows'])
R['B6'] = B6; save()

# ---------- B7 validation: reproduce SIIT audit (Table 2) on all windows ----------
def audit(Xall_iter):
    c = dict(n=0, shank=0, thigh=0, knee=0, win_knee=0, win_leg50=0)
    th = [EDGES.index((12, 13)) if (12, 13) in EDGES else EDGES.index((13, 12)), EDGES.index((16, 17)) if (16, 17) in EDGES else EDGES.index((17, 16))]
    sh = [EDGES.index((13, 14)) if (13, 14) in EDGES else EDGES.index((14, 13)), EDGES.index((17, 18)) if (17, 18) in EDGES else EDGES.index((18, 17))]
    for Y in Xall_iter:
        dev, _ = bone_dev(Y); kn = knee(Y); n = len(Y)
        c['n'] += n; c['shank'] += (dev[:, :, sh] > .2).sum(); c['thigh'] += (dev[:, :, th] > .2).sum(); c['knee'] += (kn < 90).sum()
        c['win_knee'] += (kn < 90).any((1, 2)).sum(); c['win_leg50'] += (dev[:, :, th + sh] > .5).any((1, 2)).sum()
    n = c['n']
    return dict(windows=n, shank_dev_gt20_frames_pct=100 * c['shank'] / (n * 80), thigh_dev_gt20_frames_pct=100 * c['thigh'] / (n * 80),
                knee_lt90_frames_pct=100 * c['knee'] / (n * 80), windows_knee_lt90_pct=100 * c['win_knee'] / n, windows_leg_dev_gt50_pct=100 * c['win_leg50'] / n)
ALL = raw.shape[0]
R['B7_siit_audit_reproduction'] = audit(np.asarray(raw[lo:lo + 4096], np.float32) for lo in range(0, ALL, 4096))
log('B7 SIIT', R['B7_siit_audit_reproduction'])
R['total_runtime_s'] = time.time() - T0; save(); log('ALL DONE')
