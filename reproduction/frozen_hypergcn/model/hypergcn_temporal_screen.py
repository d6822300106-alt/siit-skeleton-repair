"""Baseline subclass: replace only l1..l9.tcn1 after baseline initialization."""
from model.hypergcn_base import Model as Original
from model.temporal_backends import build_temporal_backend, BACKENDS


class Model(Original):
    def __init__(self, temporal_backend='original', **kwargs):
        if temporal_backend not in BACKENDS:
            raise ValueError(temporal_backend)
        super().__init__(**kwargs)
        self.temporal_backend = temporal_backend
        if temporal_backend == 'original':
            return
        frames = 40
        for i in range(1, 10):
            block = getattr(self, f'l{i}')
            stride = 2 if i in (4, 7) else 1
            channels = block.gcn1.out_channels
            block.tcn1 = build_temporal_backend(
                temporal_backend, channels, channels, stride, self.num_point, frames)
            frames = (frames + stride - 1) // stride
