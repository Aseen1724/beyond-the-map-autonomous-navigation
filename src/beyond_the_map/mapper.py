"""Real-time Bayesian log-odds occupancy grid mapper with obstacle inflation."""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from beyond_the_map.config import MapperConfig
from beyond_the_map.types import CellState, Pose2D, SensorScan


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return integer (xs, ys) coordinates along a 2D Bresenham ray from (x0, y0) to (x1, y1)."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1

    xs = []
    ys = []
    x, y = x0, y0

    if dx >= dy:
        err = dx / 2.0
        while x != x1:
            xs.append(x)
            ys.append(y)
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            xs.append(x)
            ys.append(y)
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy

    xs.append(x1)
    ys.append(y1)
    return np.asarray(xs, dtype=np.int32), np.asarray(ys, dtype=np.int32)


class OccupancyGridMapper:
    """Maintains a real-time 2D probabilistic occupancy grid from LiDAR scans."""

    def __init__(self, width_m: float, height_m: float, config: MapperConfig) -> None:
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.config = config
        self.resolution = config.resolution
        self.width_cells = int(round(self.width_m / self.resolution))
        self.height_cells = int(round(self.height_m / self.resolution))

        # Log-odds initialized at 0.0 (p = 0.5, unknown)
        self.log_odds = np.zeros((self.height_cells, self.width_cells), dtype=np.float32)
        self.grid = np.full(
            (self.height_cells, self.width_cells),
            CellState.UNKNOWN.value,
            dtype=np.int8,
        )
        self.inflated_occupied = np.zeros((self.height_cells, self.width_cells), dtype=bool)
        self.distance_field_m = np.full(
            (self.height_cells, self.width_cells), 10.0, dtype=np.float32
        )

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates (m) to grid indices (gx, gy)."""
        gx = int(math.floor(x / self.resolution))
        gy = int(math.floor(y / self.resolution))
        gx = max(0, min(self.width_cells - 1, gx))
        gy = max(0, min(self.height_cells - 1, gy))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices (gx, gy) to world cell center (m)."""
        return (gx + 0.5) * self.resolution, (gy + 0.5) * self.resolution

    def update(self, pose: Pose2D, scan: SensorScan) -> None:
        """Integrate a new LiDAR scan into the log-odds map and refresh inflation layers."""
        gx0, gy0 = self.world_to_grid(pose.x, pose.y)
        cfg = self.config

        for i in range(len(scan.ranges)):
            ex, ey = scan.endpoints_world[i]
            gx1, gy1 = self.world_to_grid(float(ex), float(ey))
            xs, ys = bresenham_line(gx0, gy0, gx1, gy1)

            if len(xs) > 1:
                free_x = xs[:-1]
                free_y = ys[:-1]
                self.log_odds[free_y, free_x] = np.clip(
                    self.log_odds[free_y, free_x] + cfg.l_free,
                    cfg.l_min,
                    cfg.l_max,
                )

            if scan.hits[i]:
                self.log_odds[gy1, gx1] = np.clip(
                    self.log_odds[gy1, gx1] + cfg.l_occ,
                    cfg.l_min,
                    cfg.l_max,
                )
            else:
                self.log_odds[gy1, gx1] = np.clip(
                    self.log_odds[gy1, gx1] + cfg.l_free,
                    cfg.l_min,
                    cfg.l_max,
                )

        # Ensure robot's immediate footprint is marked free
        self.log_odds[gy0, gx0] = cfg.l_min

        self._refresh_layers()

    def clear_local_window(self, pose: Pose2D, radius_m: float = 0.6) -> None:
        """Reset transient/dynamic occupied cells near the robot during recovery."""
        gx0, gy0 = self.world_to_grid(pose.x, pose.y)
        rad_cells = max(1, int(round(radius_m / self.resolution)))
        y0 = max(0, gy0 - rad_cells)
        y1 = min(self.height_cells, gy0 + rad_cells + 1)
        x0 = max(0, gx0 - rad_cells)
        x1 = min(self.width_cells, gx0 + rad_cells + 1)
        self.log_odds[y0:y1, x0:x1] = np.minimum(self.log_odds[y0:y1, x0:x1], 0.0)
        self._refresh_layers()

    def _refresh_layers(self) -> None:
        """Update discrete cell states, inflated obstacle mask, and Euclidean distance field."""
        cfg = self.config
        self.grid.fill(CellState.UNKNOWN.value)
        self.grid[self.log_odds >= cfg.occ_threshold] = CellState.OCCUPIED.value
        self.grid[self.log_odds <= cfg.free_threshold] = CellState.FREE.value

        occ_mask = (self.grid == CellState.OCCUPIED.value).astype(np.uint8)
        if np.any(occ_mask):
            # Distance transform expects 0 at obstacles and >0 elsewhere
            free_for_dt = (1 - occ_mask).astype(np.uint8)
            dist_cells = cv2.distanceTransform(free_for_dt, cv2.DIST_L2, 5)
            self.distance_field_m = dist_cells * self.resolution
            self.inflated_occupied = self.distance_field_m <= cfg.inflation_radius
        else:
            self.distance_field_m.fill(10.0)
            self.inflated_occupied.fill(False)

    def explored_ratio(self) -> float:
        """Return fraction of cells that are no longer UNKNOWN."""
        known = np.count_nonzero(self.grid != CellState.UNKNOWN.value)
        return float(known) / float(self.grid.size)

    def probability_map(self) -> np.ndarray:
        """Return occupancy probabilities in [0, 1] via logistic transform."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))
