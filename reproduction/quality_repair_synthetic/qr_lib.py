"""Quality cues and repair operator, identical to the training pipeline.

mmap_uncompressed_npz_member and _interpolate_masked_joint are extracted verbatim
from the Hyper-GCN repository so that this module needs only numpy.
"""
import ast, os, struct, zipfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1] / 'frozen_hypergcn'
DATA = Path(os.environ.get('SIIT_DATA', 'siit393_40_coors_labels.npz')).resolve()
SPLIT = Path(os.environ.get('SIIT_FOLD9_SPLIT', 'fold_9_indices.npz')).resolve()
EDGES = [(0, 1), (1, 2), (3, 2), (4, 2), (5, 4), (6, 5), (7, 6), (8, 2), (9, 8), (10, 9), (11, 10),
         (12, 0), (13, 12), (14, 13), (15, 14), (16, 0), (17, 16), (18, 17), (19, 18)]
DT = 1 / 20


def _extract(path, name, cls=None):
    tree = ast.parse(Path(path).read_text())
    body = tree.body
    if cls:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    env = dict(np=np, zipfile=zipfile, struct=struct)
    exec(compile(ast.Module([node], []), str(path), 'exec'), env)
    return env[name]


mmap_member = _extract(REPO / 'feeders/feeder_siit.py', 'mmap_uncompressed_npz_member')
interpolate = _extract(REPO / 'feeders/feeder_siit_q2.py', '_interpolate_masked_joint', cls='Feeder')


def cues(x):
    """x: raw coordinates (n, T, V, 3) -> velocity, jerk, bone deviation (n, T, V)."""
    x = np.asarray(x, np.float32); n, T, V, _ = x.shape; rel = x - x[:, :, :1]
    vel = np.full((n, T, V), np.nan, np.float32); jerk = vel.copy(); bone = np.zeros((n, T, V), np.float32)
    vel[:, 1:] = np.linalg.norm(np.diff(rel, axis=1), axis=-1) / DT
    acc = np.diff(rel, n=2, axis=1) / DT ** 2
    jerk[:, 2:-1] = np.linalg.norm(np.diff(acc, axis=1), axis=-1) / DT
    L = np.stack([np.linalg.norm(x[:, :, u] - x[:, :, w], axis=-1) for u, w in EDGES], -1)
    med = np.median(L, axis=1, keepdims=True); dev = np.abs(L - med) / (med + 1e-12)
    for e, (u, w) in enumerate(EDGES):
        for j in (u, w): bone[:, :, j] = np.maximum(bone[:, :, j], dev[:, :, e])
    return vel, jerk, bone


def cue_flags(x, stats):
    """Binary cue activations (velocity, jerk, bone), same thresholds as the pipeline."""
    vel, jerk, bone = cues(x)
    with np.errstate(invalid='ignore'):
        zv = .6745 * (vel - stats['vel_median']) / (stats['vel_mad'] + 1e-12)
        zj = .6745 * (jerk - stats['jerk_median']) / (stats['jerk_mad'] + 1e-12)
    return zv > 5, zj > 5, bone > .2


RULES = {'velocity only': lambda v, j, b: v, 'jerk only': lambda v, j, b: j, 'bone only': lambda v, j, b: b,
         'velocity AND jerk': lambda v, j, b: v & j, 'velocity AND bone': lambda v, j, b: v & b,
         'jerk AND bone': lambda v, j, b: j & b, 'any 1 of 3': lambda v, j, b: v | j | b,
         '2 of 3 (proposed)': lambda v, j, b: (v.astype('u1') + j + b) >= 2, 'all 3': lambda v, j, b: v & j & b}


def gate(mask, threshold=.05):
    return mask.reshape(len(mask), -1).mean(1) > threshold


def repair(hip_rel, mask):
    """Apply the training-time interpolation to hip-relative coordinates (n, T, V, 3)."""
    out = np.array(hip_rel, np.float32, copy=True)
    for i in range(len(out)):
        if mask[i].any():
            data = out[i].transpose(2, 0, 1)[..., None].copy()
            interpolate(data, mask[i]); out[i] = data[..., 0].transpose(1, 2, 0)
    return out
