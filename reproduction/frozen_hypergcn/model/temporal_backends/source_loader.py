"""Load only named temporal definitions from pinned original checkouts.

AST extraction avoids importing source graph packages or requiring MMCV for
DG-TCN's unused norm=None helper. Original files/licenses remain intact.
"""
import ast
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3] / 'third_party_temporal_sources'
COMMITS = {
    'pyskl': 'f2bf3a6b08e2e8dec744692d64efdb187fd6719a',
    'tse_gcn': '65ed7f17f2f8a7c02d1371bc2b6c6356e4c126cd',
    'SelectiveHCN': '1f624c5debd03925f0732d1d732c69c46d1fc39d',
    'ST-TR': '4976552beb05cc7e40daf22829a006ded70adc93',
}


def verified_file(repo, relative):
    root = ROOT / repo
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMITS[repo]:
        raise RuntimeError(f'Source commit changed: {repo}: {commit}')
    # Also reject edited working-tree sources at the same HEAD.
    raw = subprocess.check_output(['git', '-C', str(root), 'show', f'HEAD:{relative}'])
    path = root / relative
    if path.read_bytes().replace(b'\r\n', b'\n') != raw.replace(b'\r\n', b'\n'):
        raise RuntimeError(f'Source modified: {path}')
    return path


def definitions(repo, relative, names, env, transform=None):
    path = verified_file(repo, relative)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise RuntimeError(f'Missing source definitions in {path}')
    tree = ast.Module(body=selected, type_ignores=[])
    if transform:
        tree = transform.visit(tree)
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), env)


def namespace():
    return dict(torch=torch, nn=nn, F=F, F_func=F, np=np, math=math)


@lru_cache(None)
def load_dgtcn():
    env = namespace()
    definitions('pyskl', 'pyskl/models/gcns/utils/init_func.py', ['bn_init', 'conv_init'], env)
    definitions('pyskl', 'pyskl/models/gcns/utils/tcn.py', ['unit_tcn', 'dgmstcn'], env)
    # dgmstcn invokes unit_tcn exclusively with norm=None: MMCV is not called.
    return env['dgmstcn']


class DeviceLocal(ast.NodeTransformer):
    """Remove only upstream's global cuda:0 allocation in drop-connect."""
    def visit_keyword(self, node):
        if node.arg == 'device' and isinstance(node.value, ast.Name) and node.value.id == 'device':
            node.value = ast.Attribute(value=ast.Name(id='weights', ctx=ast.Load()), attr='device', ctx=ast.Load())
        return self.generic_visit(node)


@lru_cache(None)
def load_tsa():
    env = namespace()
    env.update(dropout=False, scale_norm=False, save=False, multi_matmul=False)
    definitions('ST-TR', 'code/st_gcn/net/net.py', ['Unit2D', 'conv_init'], env)
    definitions('ST-TR', 'code/st_gcn/net/temporal_transformer.py', ['tcn_unit_attention', 'ScaleNorm'], env, DeviceLocal())
    return env['tcn_unit_attention']


@lru_cache(None)
def load_stc():
    # Native 25-joint primitive retained for correctness/boundary diagnostics.
    env = namespace()
    definitions('SelectiveHCN', 'model/utils.py', ['conv_init', 'fc_init', 'bn_init'], env)
    definitions('SelectiveHCN', 'model/selectframe_tc.py', ['SelectframeTemConv'], env)
    return env['SelectframeTemConv']
