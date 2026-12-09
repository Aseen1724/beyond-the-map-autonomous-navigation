"""Core data structures for Beyond the Map autonomous navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional, Tuple

import numpy as np


class CellState(int, Enum):
    """Discrete occupancy grid cell classification."""

    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 1


class RecoveryMode(str, Enum):
    """Active state of the closed-loop recovery state machine."""

    NORMAL = "normal"
    ROTATE_SCAN = "rotate_scan"
    BACKTRACK = "backtrack"
    FORCE_REPLAN = "force_replan"


@dataclass(frozen=True)
class Pose2D:
    """2D robot pose in world coordinates (meters, radians)."""

    x: float
    y: float
    theta: float = 0.0

    def distance_to(self, other: Pose2D) -> float:
        """Return Euclidean distance in meters to another pose."""
        return math.hypot(self.x - other.x, self.y - other.y)

    def normalized_angle(self) -> float:
        """Return heading wrapped to [-pi, pi]."""
        return math.atan2(math.sin(self.theta), math.cos(self.theta))


@dataclass(frozen=True)
class Velocity:
    """Differential-drive / unicycle velocity command."""

    v: float  # linear velocity (m/s)
    omega: float  # angular velocity (rad/s)


@dataclass
class DynamicObstacle:
    """Moving obstacle in the indoor environment."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.28
    waypoints: Optional[List[Tuple[float, float]]] = None
    speed: float = 0.45
    _waypoint_idx: int = field(default=0, repr=False)

    def step(self, dt: float, world_grid: np.ndarray, resolution: float) -> None:
        """Advance obstacle position, bouncing off walls or patrolling waypoints."""
        if self.waypoints and len(self.waypoints) >= 2:
            tx, ty = self.waypoints[self._waypoint_idx]
            dx = tx - self.x
            dy = ty - self.y
            dist = math.hypot(dx, dy)
            if dist < 0.12:
                self._waypoint_idx = (self._waypoint_idx + 1) % len(self.waypoints)
                tx, ty = self.waypoints[self._waypoint_idx]
                dx = tx - self.x
                dy = ty - self.y
                dist = math.hypot(dx, dy)
            if dist > 1e-6:
                self.vx = (dx / dist) * self.speed
                self.vy = (dy / dist) * self.speed

        nx = self.x + self.vx * dt
        ny = self.y + self.vy * dt

        if self._collides_with_world(nx, ny, world_grid, resolution):
            if not self._collides_with_world(nx, self.y, world_grid, resolution):
                self.vy = -self.vy
                self.x = nx
            elif not self._collides_with_world(self.x, ny, world_grid, resolution):
                self.vx = -self.vx
                self.y = ny
            else:
                self.vx = -self.vx
                self.vy = -self.vy
        else:
            self.x = nx
            self.y = ny

    def _collides_with_world(
        self, x: float, y: float, world_grid: np.ndarray, resolution: float
    ) -> bool:
        h, w = world_grid.shape
        gx = int(x / resolution)
        gy = int(y / resolution)
        cell_rad = max(1, int(math.ceil(self.radius / resolution)))
        if gx - cell_rad < 0 or gx + cell_rad >= w or gy - cell_rad < 0 or gy + cell_rad >= h:
            return True
        patch = world_grid[
            gy - cell_rad : gy + cell_rad + 1, gx - cell_rad : gx + cell_rad + 1
        ]
        return bool(np.any(patch > 0))


@dataclass
class SensorScan:
    """2D LiDAR / depth scan in the robot's local frame plus world endpoints."""

    angles: np.ndarray  # (N,) relative angles in [-fov/2, fov/2]
    ranges: np.ndarray  # (N,) measured distances in meters
    max_range: float
    hits: np.ndarray  # (N,) bool, True if ray hit an obstacle (< max_range)
    endpoints_world: np.ndarray  # (N, 2) world (x, y) coordinates of ray endpoints


@dataclass
class TrackedDynamicCluster:
    """Estimated moving obstacle cluster detected across consecutive scans."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    confidence: float = 1.0


@dataclass
class NavigationMetrics:
    """Summary telemetry collected during an autonomous navigation run."""

    scenario: str
    reached_goal: bool = False
    steps: int = 0
    sim_time_sec: float = 0.0
    path_length_m: float = 0.0
    straight_line_dist_m: float = 0.0
    replans: int = 0
    dynamic_obstacles_detected: int = 0
    recovery_triggers: int = 0
    collisions: int = 0
    explored_ratio: float = 0.0
    final_goal_dist_m: float = 0.0
    termination_reason: str = "running"

    def to_dict(self) -> dict:
        """Serialize metrics to a plain dictionary."""
        return {
            "scenario": self.scenario,
            "reached_goal": self.reached_goal,
            "steps": self.steps,
            "sim_time_sec": round(self.sim_time_sec, 3),
            "path_length_m": round(self.path_length_m, 3),
            "straight_line_dist_m": round(self.straight_line_dist_m, 3),
            "replans": self.replans,
            "dynamic_obstacles_detected": self.dynamic_obstacles_detected,
            "recovery_triggers": self.recovery_triggers,
            "collisions": self.collisions,
            "explored_ratio": round(self.explored_ratio, 4),
            "final_goal_dist_m": round(self.final_goal_dist_m, 3),
            "termination_reason": self.termination_reason,
        }
