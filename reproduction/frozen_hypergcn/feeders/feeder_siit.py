"""Memory-efficient SIIT-CN-B feeder for the frozen subject-disjoint folds."""
import os
import struct
import zipfile

import numpy as np
from torch.utils.data import Dataset


# Exact four-stream bone convention used by the official NW-UCLA feeder.
UCLA_BONE_PAIRS = [
    (1, 2), (2, 3), (3, 3), (4, 3), (5, 3), (6, 5), (7, 6),
    (8, 7), (9, 3), (10, 9), (11, 10), (12, 11), (13, 1),
    (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
    (20, 19),
]

# COCO-17 convention used by the local SUSTech1K/CASIA-B ViTPose/HRNet data.
# The directed pairs form a spanning tree of the standard COCO physical graph;
# direction matters only for the derived bone stream (child - parent).
COCO17_BONE_PAIRS = [
    (1, 2), (2, 4), (3, 5), (4, 6), (5, 7), (7, 6),
    (8, 6), (9, 7), (10, 8), (11, 9),
    (12, 6), (13, 7), (14, 12), (15, 13), (16, 14), (17, 15),
]

LAYOUTS = {
    'ucla20': {'shape': (40, 20, 3), 'bone_pairs': UCLA_BONE_PAIRS},
    'coco17': {'shape': (40, 17, 2), 'bone_pairs': COCO17_BONE_PAIRS},
}


def mmap_uncompressed_npz_member(npz_path, key):
    """Map an uncompressed .npy member without loading the multi-GB NPZ."""
    member = key + '.npy'
    with zipfile.ZipFile(npz_path) as archive:
        info = archive.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError('{} must be ZIP_STORED for mmap'.format(member))
        header_offset = info.header_offset
    with open(npz_path, 'rb') as handle:
        handle.seek(header_offset)
        local = handle.read(30)
        if len(local) != 30 or local[:4] != b'PK\x03\x04':
            raise ValueError('Invalid ZIP local header')
        name_len, extra_len = struct.unpack('<HH', local[26:30])
        handle.seek(header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        data_offset = handle.tell()
    return np.memmap(npz_path, mode='r', dtype=dtype, offset=data_offset,
                     shape=shape, order='F' if fortran else 'C')


class Feeder(Dataset):
    def __init__(self, data_path, split_path, split='train',
                 coordinate_key='X_hip', stream='joint', debug=False,
                 layout='ucla20'):
        if coordinate_key not in ('X_raw', 'X_hip', 'X_cob'):
            raise ValueError('Unknown coordinate key: ' + coordinate_key)
        if stream not in ('joint', 'bone', 'joint_motion', 'bone_motion'):
            raise ValueError('Unknown stream: ' + stream)
        if layout not in LAYOUTS:
            raise ValueError('Unknown skeleton layout: ' + layout)
        self.data_path = os.path.abspath(os.path.expandvars(os.path.expanduser(data_path)))
        self.split_path = os.path.abspath(os.path.expandvars(os.path.expanduser(split_path)))
        self.coordinate_key = coordinate_key
        self.stream = stream
        self.debug = debug
        self.layout = layout
        self.expected_shape = LAYOUTS[layout]['shape']
        self.bone_pairs = LAYOUTS[layout]['bone_pairs']
        if self.data_path.endswith('.npy'):
            self.data = np.load(self.data_path, mmap_mode='r', allow_pickle=False)
        else:
            self.data = mmap_uncompressed_npz_member(self.data_path, coordinate_key)

        with np.load(self.split_path, allow_pickle=False) as fold:
            if split == 'train':
                self.indices = fold['train_idx'].copy()
                self.targets = fold['train_class_label'].copy()
                self.subject_ids = fold['train_subject_id'].copy()
                self.component_ids = np.full(self.indices.shape, -1, dtype=np.int64)
            else:
                prefix = split + '_idx'
                if prefix not in fold.files:
                    raise ValueError('Unknown split: ' + split)
                self.indices = fold[prefix].copy()
                self.subject_ids = fold[split + '_subject_id'].copy()
                self.targets = self.subject_ids.copy()
                component_key = split + '_component_id'
                self.component_ids = (fold[component_key].copy()
                                      if component_key in fold.files else
                                      np.full(self.indices.shape, -1, dtype=np.int64))
        if debug:
            self.indices = self.indices[:128]
            self.targets = self.targets[:128]
            self.subject_ids = self.subject_ids[:128]
            self.component_ids = self.component_ids[:128]
        if self.data.shape[1:] != self.expected_shape:
            raise ValueError('Expected (N,{}) for {}, got {}'.format(
                ','.join(map(str, self.expected_shape)), layout, self.data.shape))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        master_index = int(self.indices[item])
        data = np.array(self.data[master_index], dtype=np.float32, copy=True)
        if 'bone' in self.stream:
            bone = np.zeros_like(data)
            for child, parent in self.bone_pairs:
                bone[:, child - 1] = data[:, child - 1] - data[:, parent - 1]
            data = bone
        if 'motion' in self.stream:
            motion = np.zeros_like(data)
            motion[:-1] = data[1:] - data[:-1]
            data = motion
        data = data.transpose(2, 0, 1)[..., None]  # C,T,V,M
        metadata = np.asarray(
            [master_index, self.subject_ids[item], self.component_ids[item]],
            dtype=np.int64)
        return data, int(self.targets[item]), metadata

    def top_k(self, score, top_k):
        rank = score.argsort()
        return np.mean([label in rank[i, -top_k:]
                        for i, label in enumerate(self.targets)])


def import_class(name):
    components = name.split('.')
    module = __import__(components[0])
    for component in components[1:]:
        module = getattr(module, component)
    return module
