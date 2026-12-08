"""Embedding-level ensemble of the Original (Q0) and QA Repair (Q2) checkpoints of one fold.

Raw (unrepaired) validation and test inputs.  Each model's window embedding is L2-normalised and the
two are concatenated, so the template cosine similarity approximates the mean of the two models' cosine
similarities between window-averaged features.  Single-model metrics are recomputed in the same pass.
"""
import argparse, json, importlib, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from feeders.feeder_siit import Feeder
from evaluation.siit_retrieval import evaluate_component_retrieval


def extract(model, loader, device):
    model.eval(); cap = []; E = []; M = []
    hook = model.fc.register_forward_pre_hook(lambda m, x: cap.append(x[0].detach().cpu().numpy().copy()))
    try:
        with torch.no_grad():
            for data, _, meta in loader:
                model(data.float().to(device, non_blocking=True)); E.append(cap.pop()); M.append(meta.numpy())
    finally:
        hook.remove()
    return np.concatenate(E), np.concatenate(M)


def metrics(e, md):
    return {k: 100 * v for k, v in evaluate_component_retrieval(e, md[:, 1], md[:, 2]).items() if k in ('rank1', 'rank5', 'mAP')}


def unit(e):
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    for k in ['data', 'split', 'jobs', 'output']: p.add_argument('--' + k, required=True)
    p.add_argument('--fold', type=int, required=True); a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0'
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True
    kw = dict(data_path=a.data, split_path=a.split, coordinate_key='X_hip', stream='joint')
    sets = {'val': Feeder(split='val_eval_main', **kw), 'test': Feeder(split='test_eval_main', **kw)}
    emb = {}; md = {}
    for job in json.loads(a.jobs):
        cp = torch.load(job['checkpoint'], map_location='cpu', weights_only=False); cfg = cp['config']
        mod, name = cfg['model'].rsplit('.', 1)
        model = getattr(importlib.import_module(mod), name)(**cfg['model_args']).to(device)
        model.load_state_dict({k: v for k, v in cp['model'].items() if not (k.endswith('.physical_mask') or k.endswith('.virtual_mask'))}, strict=True)
        for part, ds in sets.items():
            e, m = extract(model, DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True), device)
            emb[(job['condition'], part)] = e
            if part in md: assert np.array_equal(md[part], m)
            md[part] = m
        del model; torch.cuda.empty_cache()
    res = dict(fold=a.fold)
    for part in sets:
        res[part] = {c: metrics(emb[(c, part)], md[part]) for c in ['Q0', 'Q2']}
        res[part]['ENS'] = metrics(np.concatenate([unit(emb[('Q0', part)]), unit(emb[('Q2', part)])], axis=1), md[part])
        print(part, json.dumps(res[part]), flush=True)
    (out / 'ens_result.json').write_text(json.dumps(res, indent=2))
    print('DONE fold', a.fold, flush=True)


if __name__ == '__main__':
    main()
