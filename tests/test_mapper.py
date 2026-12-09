"""Tests for OccupancyGridMapper log-odds updates and inflation layers."""

import math
import numpy as np

from beyond_the_map.config import MapperConfig, SensorConfig
from beyond_the_map.environment import IndoorEnvironment
from beyond_the_map.mapper import OccupancyGridMapper, bresenham_line
from beyond_the_map.types import CellState, Pose2D


def test_bresenham_line_endpoints() -> None:
    xs, ys = bresenham_line(1, 2, 6, 4)
    assert xs[0] == 1 and ys[0] == 2
    assert xs[-1] == 6 and ys[-1] == 4
    assert len(xs) == len(ys) >= 5


def test_occupancy_mapper_updates_free_and_occupied() -> None:
    grid = np.zeros((60, 60), dtype=np.uint8)
    grid[:, 40] = 1  # vertical wall at x = 4.0m
    env = IndoorEnvironment(
        width_m=6.0,
        height_m=6.0,
        resolution=0.1,
        static_grid=grid,
        start_pose=Pose2D(1.5, 3.0, 0.0),
        goal_pose=Pose2D(5.0, 3.0, 0.0),
    )
    mapper = OccupancyGridMapper(6.0, 6.0, MapperConfig(resolution=0.1, inflation_radius=0.25))
    sensor_cfg = SensorConfig(num_rays=72, fov_rad=2.0 * math.pi, max_range=5.0, range_noise_std=0.0)

    assert mapper.explored_ratio() == 0.0
    for _ in range(3):
        scan = env.raycast(env.start_pose, sensor_cfg)
        mapper.update(env.start_pose, scan)

    assert mapper.explored_ratio() > 0.1
    gx_free, gy_free = mapper.world_to_grid(2.5, 3.0)
    assert mapper.grid[gy_free, gx_free] == CellState.FREE.value

    gx_wall, gy_wall = mapper.world_to_grid(4.05, 3.0)
    assert mapper.grid[gy_wall, gx_wall] == CellState.OCCUPIED.value
    assert mapper.inflated_occupied[gy_wall, gx_wall]


def test_clear_local_window() -> None:
    mapper = OccupancyGridMapper(4.0, 4.0, MapperConfig(resolution=0.1))
    gx, gy = mapper.world_to_grid(2.0, 2.0)
    mapper.log_odds[gy, gx] = 3.0
    mapper._refresh_layers()
    assert mapper.grid[gy, gx] == CellState.OCCUPIED.value

    mapper.clear_local_window(Pose2D(2.0, 2.0, 0.0), radius_m=0.4)
    assert mapper.log_odds[gy, gx] <= 0.0
    assert mapper.grid[gy, gx] != CellState.OCCUPIED.value
