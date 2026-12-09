"""Unfamiliar indoor environment simulator with 2D LiDAR raycasting and dynamic obstacles."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from beyond_the_map.config import SensorConfig
from beyond_the_map.types import DynamicObstacle, Pose2D, SensorScan


class IndoorEnvironment:
    """Ground-truth indoor world unknown to the robot at start of navigation."""

    def __init__(
        self,
        width_m: float,
        height_m: float,
        resolution: float,
        static_grid: np.ndarray,
        start_pose: Pose2D,
        goal_pose: Pose2D,
        dynamic_obstacles: Optional[List[DynamicObstacle]] = None,
        name: str = "custom",
    ) -> None:
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.resolution = float(resolution)
        self.static_grid = static_grid.astype(np.uint8)
        self.height_cells, self.width_cells = self.static_grid.shape
        self.start_pose = start_pose
        self.goal_pose = goal_pose
        self.dynamic_obstacles: List[DynamicObstacle] = dynamic_obstacles or []
        self.name = name

    def step(self, dt: float) -> None:
        """Advance all dynamic obstacles by dt seconds."""
        for obs in self.dynamic_obstacles:
            obs.step(dt, self.static_grid, self.resolution)

    def check_collision(self, pose: Pose2D, robot_radius: float) -> bool:
        """Return True if the robot footprint intersects a wall or dynamic obstacle."""
        gx = int(pose.x / self.resolution)
        gy = int(pose.y / self.resolution)
        cell_rad = int(math.ceil(robot_radius / self.resolution))
        if (
            gx - cell_rad < 0
            or gx + cell_rad >= self.width_cells
            or gy - cell_rad < 0
            or gy + cell_rad >= self.height_cells
        ):
            return True

        y0 = max(0, gy - cell_rad)
        y1 = min(self.height_cells, gy + cell_rad + 1)
        x0 = max(0, gx - cell_rad)
        x1 = min(self.width_cells, gx + cell_rad + 1)
        patch = self.static_grid[y0:y1, x0:x1]
        if np.any(patch > 0):
            ys, xs = np.nonzero(patch > 0)
            wx = (x0 + xs + 0.5) * self.resolution
            wy = (y0 + ys + 0.5) * self.resolution
            dists = np.hypot(wx - pose.x, wy - pose.y)
            if np.any(dists < robot_radius + 0.25 * self.resolution):
                return True

        for obs in self.dynamic_obstacles:
            if math.hypot(pose.x - obs.x, pose.y - obs.y) < (robot_radius + obs.radius * 0.9):
                return True

        return False

    def raycast(
        self,
        pose: Pose2D,
        sensor_cfg: SensorConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> SensorScan:
        """Simulate a 2D LiDAR scan from `pose` against static walls and dynamic obstacles."""
        num_rays = sensor_cfg.num_rays
        fov = sensor_cfg.fov_rad
        if abs(fov - 2.0 * math.pi) < 1e-3:
            rel_angles = np.linspace(-math.pi, math.pi, num_rays, endpoint=False)
        else:
            rel_angles = np.linspace(-fov / 2.0, fov / 2.0, num_rays)

        world_angles = pose.theta + rel_angles
        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)

        step_size = self.resolution * 0.45
        t_steps = np.arange(step_size, sensor_cfg.max_range + step_size, step_size)

        # Ray-march against static occupancy grid: shape (num_rays, num_steps)
        rx = pose.x + cos_a[:, None] * t_steps[None, :]
        ry = pose.y + sin_a[:, None] * t_steps[None, :]
        gx = np.floor(rx / self.resolution).astype(np.int32)
        gy = np.floor(ry / self.resolution).astype(np.int32)

        in_bounds = (
            (gx >= 0)
            & (gx < self.width_cells)
            & (gy >= 0)
            & (gy < self.height_cells)
        )
        gx_clipped = np.clip(gx, 0, self.width_cells - 1)
        gy_clipped = np.clip(gy, 0, self.height_cells - 1)
        static_hit_mask = (~in_bounds) | (self.static_grid[gy_clipped, gx_clipped] > 0)

        has_static_hit = np.any(static_hit_mask, axis=1)
        first_hit_idx = np.argmax(static_hit_mask, axis=1)
        ranges = np.where(
            has_static_hit,
            t_steps[first_hit_idx],
            sensor_cfg.max_range,
        ).astype(np.float64)
        hits = has_static_hit.copy()

        # Analytic ray-circle intersection for dynamic obstacles
        for obs in self.dynamic_obstacles:
            ox = obs.x - pose.x
            oy = obs.y - pose.y
            proj = ox * cos_a + oy * sin_a
            perp_sq = (ox * ox + oy * oy) - proj * proj
            r_sq = obs.radius * obs.radius
            valid = (proj > 0.0) & (perp_sq <= r_sq)
            if np.any(valid):
                delta = np.sqrt(np.maximum(0.0, r_sq - perp_sq[valid]))
                t_hit = proj[valid] - delta
                closer = (t_hit > 0.05) & (t_hit < ranges[valid])
                if np.any(closer):
                    idx_valid = np.flatnonzero(valid)[closer]
                    ranges[idx_valid] = t_hit[closer]
                    hits[idx_valid] = True

        if rng is not None and sensor_cfg.range_noise_std > 0.0:
            noise = rng.normal(0.0, sensor_cfg.range_noise_std, size=num_rays)
            ranges = np.where(hits, np.clip(ranges + noise, 0.05, sensor_cfg.max_range), ranges)

        endpoints_x = pose.x + ranges * cos_a
        endpoints_y = pose.y + ranges * sin_a
        endpoints_world = np.column_stack((endpoints_x, endpoints_y))

        return SensorScan(
            angles=rel_angles,
            ranges=ranges,
            max_range=sensor_cfg.max_range,
            hits=hits,
            endpoints_world=endpoints_world,
        )


def _draw_wall_rect(
    grid: np.ndarray,
    resolution: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    """Fill an axis-aligned rectangular wall in world meters."""
    h, w = grid.shape
    c0 = max(0, int(round(x0 / resolution)))
    c1 = min(w, int(round(x1 / resolution)))
    r0 = max(0, int(round(y0 / resolution)))
    r1 = min(h, int(round(y1 / resolution)))
    if c1 > c0 and r1 > r0:
        grid[r0:r1, c0:c1] = 1


def _add_outer_walls(grid: np.ndarray, resolution: float, thickness: float = 0.25) -> None:
    """Add perimeter walls around the environment."""
    h, w = grid.shape
    width_m = w * resolution
    height_m = h * resolution
    _draw_wall_rect(grid, resolution, 0.0, 0.0, width_m, thickness)
    _draw_wall_rect(grid, resolution, 0.0, height_m - thickness, width_m, height_m)
    _draw_wall_rect(grid, resolution, 0.0, 0.0, thickness, height_m)
    _draw_wall_rect(grid, resolution, width_m - thickness, 0.0, width_m, height_m)


def create_scenario(
    name: str = "office",
    resolution: float = 0.10,
) -> IndoorEnvironment:
    """Create a named indoor navigation scenario ('office', 'maze', 'dynamic_corridor')."""
    key = name.lower().strip()
    if key == "office":
        return _build_office_scenario(resolution)
    if key == "maze":
        return _build_maze_scenario(resolution)
    if key == "dynamic_corridor":
        return _build_dynamic_corridor_scenario(resolution)
    raise ValueError(
        f"Unknown scenario '{name}'. Expected one of: 'office', 'maze', 'dynamic_corridor'."
    )


def _build_office_scenario(resolution: float) -> IndoorEnvironment:
    width_m, height_m = 12.0, 9.0
    grid = np.zeros((int(round(height_m / resolution)), int(round(width_m / resolution))), dtype=np.uint8)
    _add_outer_walls(grid, resolution)

    # Lower rooms with doorways to central corridor (y=3.4..5.6)
    _draw_wall_rect(grid, resolution, 0.25, 3.3, 2.2, 3.5)
    _draw_wall_rect(grid, resolution, 3.5, 3.3, 6.2, 3.5)
    _draw_wall_rect(grid, resolution, 7.6, 3.3, 11.75, 3.5)
    _draw_wall_rect(grid, resolution, 4.4, 0.25, 4.6, 3.3)
    _draw_wall_rect(grid, resolution, 8.2, 0.25, 8.4, 2.1)

    # Upper rooms with doorways to central corridor
    _draw_wall_rect(grid, resolution, 0.25, 5.6, 3.4, 5.8)
    _draw_wall_rect(grid, resolution, 4.8, 5.6, 8.6, 5.8)
    _draw_wall_rect(grid, resolution, 10.0, 5.6, 11.75, 5.8)
    _draw_wall_rect(grid, resolution, 5.4, 5.8, 5.6, 8.75)

    # Desks / interior furniture obstacles
    _draw_wall_rect(grid, resolution, 1.4, 1.3, 2.5, 2.0)
    _draw_wall_rect(grid, resolution, 6.0, 1.1, 7.0, 2.0)
    _draw_wall_rect(grid, resolution, 2.0, 6.8, 3.2, 7.6)
    _draw_wall_rect(grid, resolution, 7.2, 6.9, 8.3, 7.6)

    dynamic_obstacles = [
        DynamicObstacle(
            x=4.0,
            y=4.8,
            vx=0.42,
            vy=0.0,
            radius=0.25,
            waypoints=[(2.5, 4.8), (8.5, 4.8)],
            speed=0.45,
        ),
        DynamicObstacle(
            x=9.5,
            y=6.4,
            vx=-0.38,
            vy=0.0,
            radius=0.24,
            waypoints=[(7.2, 6.4), (10.6, 6.4)],
            speed=0.38,
        ),
    ]

    return IndoorEnvironment(
        width_m=width_m,
        height_m=height_m,
        resolution=resolution,
        static_grid=grid,
        start_pose=Pose2D(1.0, 1.0, 0.0),
        goal_pose=Pose2D(10.8, 7.6, 0.0),
        dynamic_obstacles=dynamic_obstacles,
        name="office",
    )


def _build_maze_scenario(resolution: float) -> IndoorEnvironment:
    width_m, height_m = 12.0, 9.0
    grid = np.zeros((int(round(height_m / resolution)), int(round(width_m / resolution))), dtype=np.uint8)
    _add_outer_walls(grid, resolution)

    # Winding maze walls with 1.6m+ navigable corridors
    _draw_wall_rect(grid, resolution, 2.2, 0.25, 2.45, 6.8)
    _draw_wall_rect(grid, resolution, 4.4, 2.2, 4.65, 8.75)
    _draw_wall_rect(grid, resolution, 6.6, 0.25, 6.85, 6.8)
    _draw_wall_rect(grid, resolution, 8.8, 2.2, 9.05, 8.75)

    dynamic_obstacles = [
        DynamicObstacle(
            x=5.5,
            y=3.0,
            vx=0.0,
            vy=0.4,
            radius=0.24,
            waypoints=[(5.5, 1.4), (5.5, 7.4)],
            speed=0.42,
        ),
    ]

    return IndoorEnvironment(
        width_m=width_m,
        height_m=height_m,
        resolution=resolution,
        static_grid=grid,
        start_pose=Pose2D(1.1, 1.1, math.pi / 2.0),
        goal_pose=Pose2D(10.6, 7.7, 0.0),
        dynamic_obstacles=dynamic_obstacles,
        name="maze",
    )


def _build_dynamic_corridor_scenario(resolution: float) -> IndoorEnvironment:
    width_m, height_m = 12.0, 7.0
    grid = np.zeros((int(round(height_m / resolution)), int(round(width_m / resolution))), dtype=np.uint8)
    _add_outer_walls(grid, resolution)

    # Corridor pillars
    _draw_wall_rect(grid, resolution, 3.4, 2.9, 4.1, 4.1)
    _draw_wall_rect(grid, resolution, 6.8, 1.5, 7.4, 2.5)
    _draw_wall_rect(grid, resolution, 6.8, 4.5, 7.4, 5.5)

    dynamic_obstacles = [
        DynamicObstacle(
            x=2.6,
            y=5.2,
            vx=0.0,
            vy=-0.45,
            radius=0.26,
            waypoints=[(2.6, 1.5), (2.6, 5.5)],
            speed=0.48,
        ),
        DynamicObstacle(
            x=5.4,
            y=2.0,
            vx=0.0,
            vy=0.45,
            radius=0.26,
            waypoints=[(5.4, 1.4), (5.4, 5.6)],
            speed=0.50,
        ),
        DynamicObstacle(
            x=8.8,
            y=3.5,
            vx=-0.42,
            vy=0.0,
            radius=0.26,
            waypoints=[(8.2, 3.5), (10.2, 3.5)],
            speed=0.45,
        ),
    ]

    return IndoorEnvironment(
        width_m=width_m,
        height_m=height_m,
        resolution=resolution,
        static_grid=grid,
        start_pose=Pose2D(1.0, 3.5, 0.0),
        goal_pose=Pose2D(10.8, 3.5, 0.0),
        dynamic_obstacles=dynamic_obstacles,
        name="dynamic_corridor",
    )
