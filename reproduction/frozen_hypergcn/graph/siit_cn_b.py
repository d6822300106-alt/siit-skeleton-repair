"""Kinect-v1 20-joint graph used by SIIT-CN-B.

The topology is identical to NW-UCLA, but this dedicated module prevents a
dataset migration from silently depending on a graph named for another set.
"""
import sys

sys.path.extend(['../'])
from graph import tools

JOINT_NAMES = (
    'HipCenter', 'Spine', 'ShoulderCenter', 'Head',
    'ShoulderLeft', 'ElbowLeft', 'WristLeft', 'HandLeft',
    'ShoulderRight', 'ElbowRight', 'WristRight', 'HandRight',
    'HipLeft', 'KneeLeft', 'AnkleLeft', 'FootLeft',
    'HipRight', 'KneeRight', 'AnkleRight', 'FootRight',
)

num_node = 20
self_link = [(i, i) for i in range(num_node)]
inward = [
    (0, 1), (1, 2), (3, 2), (4, 2), (5, 4), (6, 5), (7, 6),
    (8, 2), (9, 8), (10, 9), (11, 10), (12, 0), (13, 12),
    (14, 13), (15, 14), (16, 0), (17, 16), (18, 17), (19, 18),
]
outward = [(j, i) for i, j in inward]
neighbor = inward + outward


class Graph:
    def __init__(self, hyper_joints=0, labeling_mode='spatial', scale=1):
        del scale
        self.num_node = num_node
        self.self_link = self_link
        self.inward = inward
        self.outward = outward
        self.neighbor = neighbor
        self.hyper_joints = hyper_joints
        self.A = self.get_adjacency_matrix(labeling_mode)

    def get_adjacency_matrix(self, labeling_mode=None):
        if labeling_mode is None:
            return self.A
        if labeling_mode == 'spatial':
            return tools.get_spatial_graph(num_node, self_link, inward, outward)
        if labeling_mode == 'virtual_spatial':
            return tools.get_virtual_spatial_graph(
                num_node, self_link, inward, outward, self.hyper_joints)
        if labeling_mode == 'virtual_ensemble':
            return tools.get_virtual_graph_ensemble(
                num_node, self_link, inward, outward, self.hyper_joints, 8)
        raise ValueError('Unsupported labeling mode: {}'.format(labeling_mode))
