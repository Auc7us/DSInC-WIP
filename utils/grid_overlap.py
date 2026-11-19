import csv
from pathlib import Path

import cv2
import numpy as np


GRID_FIELDS = [
    "grid_cell_size_m", "grid_last_observation_step", "grid_agent_1_cells",
    "grid_agent_2_cells", "grid_intersection_cells", "grid_union_cells",
    "grid_iou", "grid_overlap_fraction_min", "grid_intersection_m2", "grid_union_m2",
]


def rotation_matrix(coefficients):
    q = np.asarray(coefficients, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
        raise ValueError("Expected a finite, nonzero xyzw quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def explored_world_cells(obstacle_map, episode, cell_size):
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Grid cell size must be positive and finite")
    mask = np.asarray(obstacle_map.explored_area, dtype=bool)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.empty((0, 2), dtype=np.int64)
    ppm = float(obstacle_map.pixels_per_meter)
    origin = np.asarray(obstacle_map._episode_pixel_origin, dtype=np.float64)
    rotation = rotation_matrix(episode.start_rotation)[[0, 2], :]
    position = np.asarray(episode.start_position, dtype=np.float64)[[0, 2]]
    linear = np.column_stack((rotation[:, 0], -rotation[:, 2])) / (ppm * cell_size)
    offset = (position + rotation[:, 0] * (origin[0] - mask.shape[0]) / ppm
              + rotation[:, 2] * origin[1] / ppm) / cell_size
    r0, r1, c0, c1 = rows.min(), rows.max()+1, cols.min(), cols.max()+1
    cropped = mask[r0:r1, c0:c1].astype(np.uint8)
    offset = offset + linear @ np.array([c0, r0])
    h, w = cropped.shape
    corners = np.array([[-.5, -.5], [w-.5, -.5], [-.5, h-.5], [w-.5, h-.5]])
    projected = corners @ linear.T + offset
    lower = np.floor(projected.min(0)).astype(np.int64) - 1
    upper = np.ceil(projected.max(0)).astype(np.int64) + 1
    affine = np.column_stack((linear, offset - lower))
    aligned = cv2.warpAffine(cropped, affine, tuple((upper-lower+1).tolist()),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    z, x = np.nonzero(aligned)
    return np.column_stack((x+lower[0], z+lower[1])).astype(np.int64)


def overlap_counts(cells_a, cells_b, cell_size, step):
    dtype = np.dtype([("x", np.int64), ("z", np.int64)])
    a = np.ascontiguousarray(cells_a, dtype=np.int64).view(dtype).reshape(-1)
    b = np.ascontiguousarray(cells_b, dtype=np.int64).view(dtype).reshape(-1)
    a, b = np.unique(a), np.unique(b)
    common = len(np.intersect1d(a, b, assume_unique=True))
    union = len(a) + len(b) - common
    smaller = min(len(a), len(b))
    values = [cell_size, step, len(a), len(b), common, union,
              common/union if union else 0., common/smaller if smaller else 0.,
              common*cell_size**2, union*cell_size**2]
    return dict(zip(GRID_FIELDS, values))


class GridOverlapLogger:
    def __init__(self, directory, cell_size=.1):
        self.path = Path(directory) / "grid_overlap_steps.csv"
        self.cell_size = cell_size
        self.metadata = None
        self.latest = None

    def start_episode(self, seed, episode_index, scene, episode_id):
        self.metadata = dict(seed=seed, episode_index=episode_index, scene=scene, episode_id=episode_id)
        self.latest = dict(zip(GRID_FIELDS, [self.cell_size, -1, 0, 0, 0, 0, 0., 0., 0., 0.]))

    def observe(self, policies, episodes, step):
        if len(policies) != 2 or len(episodes) != 2:
            raise ValueError("Grid overlap logger currently requires exactly two agents")
        cells = [explored_world_cells(p._obstacle_map, e, self.cell_size) for p, e in zip(policies, episodes)]
        self.latest = overlap_counts(*cells, self.cell_size, step)
        row = {**self.metadata, **self.latest}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if header:
                writer.writeheader()
            writer.writerow(row)
