"""Q2 feeder: conservative temporal interpolation of audited TRAIN anomalies.

The original SIIT feeder remains untouched.  Repair is applied only to the
explicit (sample, frame, joint) masks prepared by the Q2 audit script.
"""

import os

import numpy as np

from feeders.feeder_siit import Feeder as OriginalFeeder


class Feeder(OriginalFeeder):
    def __init__(self, repair_mask_path=None, *args, **kwargs):
        split = kwargs.get('split', 'train')
        super().__init__(*args, **kwargs)
        if self.stream != 'joint':
            raise ValueError('Q2 v1 is controlled for the joint stream only')
        self.repair_masks = np.zeros((0, 40, 20), dtype=bool)
        self.repair_lookup = np.full(int(self.data.shape[0]), -1,
                                     dtype=np.int32)
        # VAL/TEST omit repair_mask_path and therefore execute exactly the
        # OriginalFeeder path with no coordinate mutation.
        if repair_mask_path is None:
            return
        if split != 'train':
            raise ValueError('Q2 repair masks are permitted for TRAIN only')
        path = os.path.abspath(os.path.expandvars(
            os.path.expanduser(repair_mask_path)))
        with np.load(path, allow_pickle=False) as archive:
            sample_indices = archive['sample_indices'].astype(np.int64, copy=True)
            masks = archive['bad_masks'].astype(bool, copy=True)
        if masks.shape != (len(sample_indices), 40, 20):
            raise ValueError('Unexpected Q2 mask shape: {}'.format(masks.shape))
        if len(np.unique(sample_indices)) != len(sample_indices):
            raise ValueError('Duplicate sample indices in Q2 masks')
        self.repair_masks = masks
        size = max(int(self.data.shape[0]), int(sample_indices.max()) + 1)
        self.repair_lookup = np.full(size, -1, dtype=np.int32)
        self.repair_lookup[sample_indices] = np.arange(
            len(sample_indices), dtype=np.int32)

    @staticmethod
    def _interpolate_masked_joint(data, bad_mask):
        """Interpolate flagged T positions independently for each joint/channel."""
        time = np.arange(data.shape[1], dtype=np.float32)
        for joint in range(data.shape[2]):
            bad = bad_mask[:, joint]
            if not bad.any():
                continue
            good = ~bad
            # Do not invent a trajectory when fewer than two anchors survive.
            if int(good.sum()) < 2:
                continue
            bad_time = time[bad]
            good_time = time[good]
            for channel in range(data.shape[0]):
                values = data[channel, :, joint, 0]
                values[bad] = np.interp(
                    bad_time, good_time, values[good]).astype(
                        values.dtype, copy=False)

    def __getitem__(self, item):
        data, label, metadata = super().__getitem__(item)
        master_index = int(metadata[0])
        row = (int(self.repair_lookup[master_index])
               if master_index < len(self.repair_lookup) else -1)
        if row >= 0:
            self._interpolate_masked_joint(data, self.repair_masks[row])
        return data, label, metadata
