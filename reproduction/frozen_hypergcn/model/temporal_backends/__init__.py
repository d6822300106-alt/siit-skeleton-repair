"""Strict, source-pinned temporal operators; no spatial source imports."""
from .source_loader import load_dgtcn, load_tsa

BACKENDS = ('original', 'dgtcn', 'tsa')
VARIANT_IDS = {'original': 'T0', 'dgtcn': 'T1', 'tsa': 'T4'}


def build_temporal_backend(name, in_channels, out_channels, stride, num_point, frames):
    if name == 'dgtcn':
        return load_dgtcn()(in_channels, out_channels, stride=stride, num_joints=num_point)
    if name == 'tsa':
        cls = load_tsa()
        return cls(in_channels, out_channels, dv_factor=.25, dk_factor=.25,
                   Nh=8, n=4, relative=False, only_temporal_attention=True,
                   dropout=0, kernel_size_temporal=9, stride=stride,
                   weight_matrix=0, last=False, layer=0, device='cpu',
                   more_channels=False, drop_connect=True, num_point=num_point,
                   bn_flag=True, data_normalization=True, skip_conn=True)
    raise ValueError(name)
