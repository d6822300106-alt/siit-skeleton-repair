"""Test-time repair (TTR) evaluation of frozen Hyper-GCN checkpoints, one fold per call.

For each checkpoint (Original=Q0, QA Repair=Q2) the embedding is extracted on four inputs:
raw / repaired validation and raw / repaired test.  Repair of validation/test windows uses the
same multi-cue rule, sequence gate (r>0.05) and joint-wise interpolation as training-side repair.
The velocity/jerk median/MAD references are estimated from the TRAINING windows of the fold only,
so no validation/test coordinates enter the calibration.  No identity labels are used.
"""
import argparse, json, importlib, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from feeders.feeder_siit import Feeder, mmap_uncompressed_npz_member
from feeders.feeder_siit_q2 import Feeder as Q2Feeder
from prepare_quality import EDGES
from evaluation.siit_retrieval import evaluate_component_retrieval

DT = 1 / 20.
T, V = 40, 20


def cues(raw, idx):
    n = len(idx)
    vel = np.full((n, T, V), np.nan, np.float32); jerk = np.full((n, T, V), np.nan, np.float32)
    bone = np.zeros((n, T, V), np.float32)
    for lo in range(0, n, 1024):
        ix = idx[lo:lo + 1024]; x = np.asarray(raw[ix], dtype=np.float32); rel = x - x[:, :, 0:1]
        vel[lo:lo + len(ix), 1:] = np.linalg.norm(np.diff(rel, axis=1), axis=-1) / DT
        aa = np.diff(rel, n=2, axis=1) / (DT * DT)
        jerk[lo:lo + len(ix), 2:-1] = np.linalg.norm(np.diff(aa, axis=1), axis=-1) / DT
        L = np.stack([np.linalg.norm(x[:, :, u] - x[:, :, w], axis=-1) for u, w in EDGES], axis=-1)
        med = np.median(L, axis=1, keepdims=True); dev = np.abs(L - med) / (med + 1e-12)
        bd = np.zeros((len(ix), T, V), np.float32)
        for e, (u, w) in enumerate(EDGES):
            bd[:, :, u] = np.maximum(bd[:, :, u], dev[:, :, e]); bd[:, :, w] = np.maximum(bd[:, :, w], dev[:, :, e])
        bone[lo:lo + len(ix)] = bd
    return vel, jerk, bone


def joint_stats(metric):
    m = np.empty(V); d = np.empty(V)
    for j in range(V):
        v = metric[..., j].ravel(); v = v[np.isfinite(v)]
        m[j] = np.median(v); d[j] = np.median(np.abs(v - m[j]))
    return m, d


def repair_masks(raw, idx, st, gate=0.05):
    vel, jerk, bone = cues(raw, idx)
    with np.errstate(invalid='ignore'):
        zv = .6745 * (vel - st['vm']) / (st['vd'] + 1e-12); zj = .6745 * (jerk - st['jm']) / (st['jd'] + 1e-12)
        flag = ((zv > 5).astype('u1') + (bone > .2) + (zj > 5)) >= 2
    sel = flag.sum((1, 2)) / (T * V) > gate
    return {int(i): flag[k] for k, i in enumerate(idx) if sel[k]}, int(flag.sum()), int(flag[sel].sum())


class RepairedFeeder(Feeder):
    def __init__(self, masks, **kw):
        super().__init__(**kw); self.masks = masks

    def __getitem__(self, item):
        data, label, meta = super().__getitem__(item)
        mk = self.masks.get(int(meta[0]))
        if mk is not None:
            Q2Feeder._interpolate_masked_joint(data, mk)
        return data, label, meta


def extract(model, loader, device):
    model.eval(); cap = []; E = []; M = []
    hook = model.fc.register_forward_pre_hook(lambda m, x: cap.append(x[0].detach().cpu().numpy().copy()))
    try:
        with torch.no_grad():
            for data, _, meta in loader:
                model(data.float().to(device, non_blocking=True)); E.append(cap.pop()); M.append(meta.numpy())
    finally:
        hook.remove()
    e = np.concatenate(E); md = np.concatenate(M); assert np.isfinite(e).all()
    return e, md


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--split', required=True)
    p.add_argument('--fold', type=int, required=True); p.add_argument('--jobs', required=True)
    p.add_argument('--output', required=True); a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True

    raw = mmap_uncompressed_npz_member(a.data, 'X_raw')
    with np.load(a.split) as f:
        train = np.sort(f['train_idx']); val = f['val_eval_main_idx']; test = f['test_eval_main_idx']
        assert not set(f['train_subject_id']) & set(f['test_eval_main_subject_id'])
    vel, jerk, _ = cues(raw, train)
    vm, vd = joint_stats(vel); jm, jd = joint_stats(jerk); del vel, jerk
    st = dict(vm=vm, vd=vd, jm=jm, jd=jd)
    mv, fv, rv = repair_masks(raw, val, st); mt, ft, rt = repair_masks(raw, test, st)
    mask_report = dict(statistics_scope='fold_train_only', gate=0.05,
                       val_windows=len(val), val_repaired_windows=len(mv), val_flagged_points=fv, val_repaired_points=rv,
                       test_windows=len(test), test_repaired_windows=len(mt), test_flagged_points=ft, test_repaired_points=rt)
    print('MASKS', json.dumps(mask_report), flush=True)

    kw = dict(data_path=a.data, split_path=a.split, coordinate_key='X_hip', stream='joint')
    sets = {('val', 'raw'): Feeder(split='val_eval_main', **kw), ('val', 'repaired'): RepairedFeeder(mv, split='val_eval_main', **kw),
            ('test', 'raw'): Feeder(split='test_eval_main', **kw), ('test', 'repaired'): RepairedFeeder(mt, split='test_eval_main', **kw)}
    assert np.array_equal(sets[('test', 'raw')].indices, test)
    # sanity: repaired windows differ only at masked positions, others byte-identical
    k = next(iter(mt)); pos = int(np.where(test == k)[0][0])
    x0 = sets[('test', 'raw')][pos][0]; x1 = sets[('test', 'repaired')][pos][0]
    assert np.array_equal(x0[:, ~mt[k]], x1[:, ~mt[k]]) and not np.array_equal(x0, x1)

    results = dict(fold=a.fold, masks=mask_report, models={})
    for job in json.loads(a.jobs):
        cp = torch.load(job['checkpoint'], map_location='cpu', weights_only=False); cfg = cp['config']
        mod, name = cfg['model'].rsplit('.', 1)
        model = getattr(importlib.import_module(mod), name)(**cfg['model_args']).to(device)
        state = {k: v for k, v in cp['model'].items() if not (k.endswith('.physical_mask') or k.endswith('.virtual_mask'))}
        model.load_state_dict(state, strict=True)
        orig = json.loads(Path(job['result']).read_text())
        r = dict(checkpoint_epoch=cp.get('epoch'), recorded_best_epoch=orig.get('best_epoch'),
                 recorded_test={k: 100 * orig['test_eval_main'][k] for k in ['rank1', 'rank5', 'mAP']})
        for (part, kind), ds in sets.items():
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
            e, md = extract(model, loader, device)
            r[f'{part}_{kind}'] = {k: 100 * v for k, v in evaluate_component_retrieval(e, md[:, 1], md[:, 2]).items() if k in ('rank1', 'rank5', 'mAP')}
            print(job['condition'], part, kind, r[f'{part}_{kind}'], flush=True)
        r['raw_test_minus_recorded_pp'] = {k: r['test_raw'][k] - r['recorded_test'][k] for k in ['rank1', 'rank5', 'mAP']}
        results['models'][job['condition']] = r
        del model; torch.cuda.empty_cache()
    (out / 'ttr_result.json').write_text(json.dumps(results, indent=2))
    print('DONE fold', a.fold, flush=True)


if __name__ == '__main__':
    main()
