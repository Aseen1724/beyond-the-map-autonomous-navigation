"""Tests for IndoorEnvironment, scenario presets, raycasting, and dynamic obstacles."""

import math
import numpy as np
import pytest

from beyond_the_map.config import SensorConfig
from beyond_the_map.environment import IndoorEnvironment, create_scenario
from beyond_the_map.types import DynamicObstacle, Pose2D


def test_create_scenarios() -> None:
    for name in ("office", "maze", "dynamic_corridor"):
        env = create_scenario(name)
        assert env.name == name
        assert env.static_grid.shape[0] > 0
        assert env.static_grid.shape[1] > 0
        assert not env.check_collision(env.start_pose, 0.20)
        assert not env.check_collision(env.goal_pose, 0.20)

    with pytest.raises(ValueError):
        create_scenario("nonexistent_scenario")


def test_raycast_static_wall_and_dynamic_obstacle() -> None:
    grid = np.zeros((50, 50), dtype=np.uint8)
    grid[:, -1] = 1  # right wall at x = 4.9m..5.0m
    dyn = DynamicObstacle(x=2.5, y=2.5, vx=0.0, vy=0.0, radius=0.3)
    env = IndoorEnvironment(
        width_m=5.0,
        height_m=5.0,
        resolution=0.1,
        static_grid=grid,
        start_pose=Pose2D(1.0, 2.5, 0.0),
        goal_pose=Pose2D(4.0, 2.5, 0.0),
        dynamic_obstacles=[dyn],
    )
    sensor_cfg = SensorConfig(num_rays=36, fov_rad=2.0 * math.pi, max_range=6.0, range_noise_std=0.0)
    scan = env.raycast(env.start_pose, sensor_cfg)

    assert scan.ranges.shape == (36,)
    assert scan.endpoints_world.shape == (36, 2)
    # Ray pointing directly forward (angle 0.0) should hit the dynamic obstacle at x=2.5-0.3=2.2 => range ~1.2m
    forward_idx = int(np.argmin(np.abs(scan.angles)))
    assert scan.hits[forward_idx]
    assert abs(scan.ranges[forward_idx] - 1.2) < 0.1


def test_dynamic_obstacle_step_and_collision() -> None:
    grid = np.zeros((40, 40), dtype=np.uint8)
    grid[:, 0] = 1
    grid[:, -1] = 1
    obs = DynamicObstacle(x=2.0, y=2.0, vx=0.5, vy=0.0, radius=0.25)
    env = IndoorEnvironment(
        width_m=4.0,
        height_m=4.0,
        resolution=0.1,
        static_grid=grid,
        start_pose=Pose2D(1.0, 1.0, 0.0),
        goal_pose=Pose2D(3.0, 3.0, 0.0),
        dynamic_obstacles=[obs],
    )
    env.step(0.2)
    assert obs.x > 2.0
    assert env.check_collision(Pose2D(obs.x, obs.y, 0.0), 0.24)
