"""Regional virtual-joint generation for gait-specific Hyper-GCN."""
import math

import torch
import torch.nn as nn
import yaml


def load_region_spec(path, expected_joint_names):
    with open(path, 'r', encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    regions = raw['regions']
    num_joints = len(expected_joint_names)
    mask = torch.zeros(len(regions), num_joints, dtype=torch.bool)
    for region_index, region in enumerate(regions):
        indices = region['joint_indices']
        names = region['joint_names']
        if len(indices) != len(names):
            raise ValueError('Region index/name length mismatch: ' + region['region_name'])
        for index, name in zip(indices, names):
            if expected_joint_names[index] != name:
                raise ValueError(
                    'Joint definition mismatch at {}: config={} graph={}'.format(
                        index, name, expected_joint_names[index]))
            if mask[:, index].any():
                raise ValueError('Joint {} belongs to multiple regions'.format(index))
            mask[region_index, index] = True
    membership = mask.sum(0)
    if not torch.equal(membership, torch.ones_like(membership)):
        raise ValueError('Each physical joint must belong to exactly one region')
    return {
        'names': tuple(region['region_name'] for region in regions),
        'joint_names': tuple(tuple(region['joint_names']) for region in regions),
        'joint_indices': tuple(tuple(region['joint_indices']) for region in regions),
        'mask': mask,
    }


class RegionalVirtualGenerator(nn.Module):
    """Frame-wise, sample-wise soft attention constrained by body region."""
    def __init__(self, channels, region_spec, query_dim=None):
        super().__init__()
        self.channels = channels
        self.num_regions = len(region_spec['names'])
        self.query_dim = int(query_dim or max(1, channels // 8))
        self.region_names = region_spec['names']
        self.register_buffer('region_mask', region_spec['mask'].clone(),
                             persistent=False)

        self.regional_query = nn.Parameter(
            torch.empty(self.num_regions, self.query_dim))
        self.regional_token = nn.Parameter(
            torch.empty(self.num_regions, channels))
        self.key_projection = nn.Conv2d(channels, self.query_dim, 1)
        self.value_projection = nn.Conv2d(channels, channels, 1)

        nn.init.normal_(self.regional_query, 0, 1.0 / math.sqrt(self.query_dim))
        nn.init.normal_(self.regional_token, 0, 1.0 / math.sqrt(channels))
        nn.init.kaiming_normal_(self.key_projection.weight, mode='fan_out')
        nn.init.kaiming_normal_(self.value_projection.weight, mode='fan_out')
        if self.key_projection.bias is not None:
            nn.init.constant_(self.key_projection.bias, 0)
        if self.value_projection.bias is not None:
            nn.init.constant_(self.value_projection.bias, 0)

    def forward(self, x):
        # x: [N,C,T,V].  Gather is local-only; global interaction remains the
        # responsibility of the unchanged downstream Hyper-GC propagation.
        keys = self.key_projection(x)
        values = self.value_projection(x)
        scores = torch.einsum('rd,ndtv->nrtv',
                              self.regional_query, keys)
        scores = scores / math.sqrt(self.query_dim)
        mask = self.region_mask[None, :, None, :]
        scores = scores.masked_fill(~mask, float('-inf'))
        attention = torch.softmax(scores, dim=-1)
        regional = torch.einsum('nrtv,nctv->nctr', attention, values)
        regional = regional + self.regional_token.T[None, :, None, :]
        return regional, attention
