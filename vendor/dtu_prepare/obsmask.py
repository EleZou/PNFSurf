"""Official DTU reconstruction-side ObsMask lookup, used for initialization only."""
import numpy as np
from scipy.io import loadmat

from dtu_common import RAW, EVALUATION


class ObservationRegion:
    def __init__(self, scan):
        values = loadmat(EVALUATION / f'ObsMask/ObsMask{scan}_10.mat')
        self.mask = values['ObsMask'].astype(bool)
        self.bb = values['BB'].astype(np.float32)
        self.res = np.asarray(values['Res'], dtype=np.float64).reshape(-1)
        if self.res.size == 1:
            self.res = np.repeat(self.res, 3)
        assert self.res.shape == (3,) and (self.res > 0).all()
        self.scale_mat = np.load(RAW / f'scan{scan}/cameras.npz')['scale_mat_0'].astype(np.float32)

    def world_mm(self, points):
        # Identical transform to AmbiSuR cull_scan(mask_cull=False).
        return np.asarray(points, dtype=np.float64) * self.scale_mat[0, 0] + self.scale_mat[:3, 3]

    def contains(self, points, normalized=True):
        xyz = self.world_mm(points) if normalized else np.asarray(points, dtype=np.float64)
        finite = np.isfinite(xyz).all(axis=1)
        inbound = finite & (xyz >= self.bb[:1] - 60).all(1) & (xyz < self.bb[1:] + 120).all(1)
        accepted = np.zeros(len(xyz), dtype=bool)
        ids = np.flatnonzero(inbound)
        grid = np.around((xyz[ids] - self.bb[:1]) / self.res).astype(np.int64)
        valid = ((grid >= 0) & (grid < np.asarray(self.mask.shape))).all(1)
        good = grid[valid]
        accepted[ids[valid]] = self.mask[good[:, 0], good[:, 1], good[:, 2]]
        return accepted
