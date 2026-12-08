# External test on Azure Kinect Walking (15 identities) for the paired Original (Q0) / QA Repair (Q2)
# Hyper-GCN checkpoints trained on SIIT-CN-B Fold 9 and KGBD Fold 9 (seeds 1-3), plus their
# embedding-level ensembles. No training, no Azure-based selection.
# v2: Azure skeletons converted without mirroring (x and y negated) and with Kinect v1 left/right labels
#     (left/right swapped in frames where the person faces away). Results go to *_v2.csv; v1 files are kept.
# Run in Colab:  exec(open('/content/drive/MyDrive/HyperGCN_Azure_external/eval_azure_external_v2.py').read())
# Two retrieval protocols (component-template leave-one-component-out, identity-macro):
#   stream : one component per sensor stream (630); matches the earlier Azure evaluation. The other
#            sensor's recording of the same walk counts as a different component.
#   walk   : one component per walk (subject, action, trajectory; 315); both sensors of a walk are
#            merged, so a query must match a different walk of the same person.
import hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
AZ = Path('/content/drive/MyDrive/HyperGCN_Azure_external')
KG = Path('/content/drive/MyDrive/HyperGCN_KGBD_fold9_3seed')
WORK = Path('/content/azure'); WORK.mkdir(parents=True, exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

manifest = json.loads((AZ / 'manifest_v2.json').read_text())
assert sha(AZ / 'build_azure_npz_v2.py') == manifest['build_azure_npz_v2.py'], 'hash mismatch: build_azure_npz_v2.py'
for name, digest in manifest['checkpoints'].items():
    assert sha(AZ / name) == digest, 'hash mismatch: ' + name
kg_manifest = json.loads((KG / 'manifest.json').read_text())
assert sha(KG / 'code.zip') == kg_manifest['code.zip']
CODE = WORK / 'code'
if not CODE.exists():
    zipfile.ZipFile(KG / 'code.zip').extractall(WORK)
print('Inputs verified.', flush=True)

DATA = WORK / 'azure_20j_40f_v2.npz'
if not DATA.exists():
    z = WORK / 'azure.zip'
    if not z.exists():
        subprocess.run(['wget', '-q', '-O', str(z), manifest['zenodo_url']], check=True)
    assert sha(z) == manifest['zenodo_zip_sha256'], 'Zenodo archive changed'
    zipfile.ZipFile(z).extractall(WORK)
    subprocess.run([sys.executable, str(AZ / 'build_azure_npz_v2.py'), '--subjects',
                    str(WORK / 'Azure Kinect Body Tracking Dataset' / 'SUBJECTS'), '--out', str(DATA)], check=True)
import numpy as np
d = np.load(DATA)
assert hashlib.sha256(d['X_raw'].tobytes()).hexdigest() == manifest['X_raw_sha256'], 'Azure X_raw differs'
N = len(d['y']); subj = d['y']; stream = d['stream_id']; walk = d['walk_id']
split = WORK / 'azure_external_split_v2.npz'
np.savez(split, stream_idx=np.arange(N), stream_subject_id=subj, stream_component_id=stream,
         walk_idx=np.arange(N), walk_subject_id=subj, walk_component_id=walk)
print(f'Azure: {N} windows, {len(set(subj))} identities, {len(set(stream))} streams, {len(set(walk))} walks', flush=True)

sys.path.insert(0, str(CODE)); os.chdir(CODE)
import importlib, torch
from torch.utils.data import DataLoader
from feeders.feeder_siit import Feeder
from evaluation.siit_retrieval import evaluate_component_retrieval
loader = DataLoader(Feeder(data_path=str(DATA), split_path=str(split), split='stream', coordinate_key='X_hip', stream='joint'),
                    batch_size=64, shuffle=False, num_workers=2)

def embed(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); cfg = ck['config']
    mod, cls = cfg['model'].rsplit('.', 1)
    model = getattr(importlib.import_module(mod), cls)(**cfg['model_args']).cuda().eval()
    model.load_state_dict({k: v for k, v in ck['model'].items()
                           if not (k.endswith('.physical_mask') or k.endswith('.virtual_mask'))}, strict=True)
    cap, E, M = [], [], []
    hook = model.fc.register_forward_pre_hook(lambda m, x: cap.append(x[0].detach().cpu().numpy()))
    with torch.no_grad():
        for data, _, meta in loader:
            model(data.float().cuda()); E.append(cap.pop()); M.append(meta.numpy())
    hook.remove()
    M = np.concatenate(M); assert np.array_equal(M[:, 0], np.arange(N))
    return np.concatenate(E)

def metrics(E):
    out = {}
    for proto, comp in [('stream', stream), ('walk', walk)]:
        r = evaluate_component_retrieval(E, subj, comp)
        out.update({f'{proto}_rank1': 100 * r['rank1'], f'{proto}_rank5': 100 * r['rank5'], f'{proto}_mAP': 100 * r['mAP'],
                    f'{proto}_templates': r['num_templates']})
    return out

unit = lambda e: e / np.linalg.norm(e, axis=1, keepdims=True)
models = [('SIIT-CN-B', c, s, AZ / f'siit_fold9_{c}_seed{s}.pt') for s in (1, 2, 3) for c in ('Q0', 'Q2')] + \
         [('KGBD', c, s, KG / 'runs' / c / f'seed{s}' / 'best.pt') for s in (1, 2, 3) for c in ('Q0', 'Q2')]
emb, rows = {}, []
for source, cond, seed, path in models:
    emb[(source, cond, seed)] = embed(path)
    rows.append(dict(source=source, model=cond, seed=seed, **metrics(emb[(source, cond, seed)]))); print(rows[-1], flush=True)
for source in ('SIIT-CN-B', 'KGBD'):
    for seed in (1, 2, 3):
        e = np.concatenate([unit(emb[(source, 'Q0', seed)]), unit(emb[(source, 'Q2', seed)])], axis=1)
        rows.append(dict(source=source, model='ENS', seed=seed, **metrics(e))); print(rows[-1], flush=True)

import pandas as pd
df = pd.DataFrame(rows); df.to_csv(AZ / 'azure_external_runs_v2.csv', index=False)
summary = []
for source in ('SIIT-CN-B', 'KGBD'):
    for proto in ('walk', 'stream'):
        for metric in ('rank1', 'rank5', 'mAP'):
            col = f'{proto}_{metric}'
            w = df[df.source == source].pivot(index='seed', columns='model', values=col)
            line = dict(source=source, protocol=proto, metric=metric)
            for m in ('Q0', 'Q2', 'ENS'):
                line[m] = f'{w[m].mean():.2f} ± {w[m].std(ddof=1):.2f}'
            for m in ('Q2', 'ENS'):
                dd = w[m] - w['Q0']
                line[f'{m}-Q0'] = f'{dd.mean():+.2f} ({" / ".join(f"{x:+.2f}" for x in dd)})'
            summary.append(line)
sm = pd.DataFrame(summary); sm.to_csv(AZ / 'azure_external_paired_v2.csv', index=False)
pd.set_option('display.width', 250); print(sm.to_string(index=False))
