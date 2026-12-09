"""Tests for DynamicObstacleDetector and DynamicWindowApproach."""

import math
import numpy as np

from beyond_the_map.config import DWAConfig, MapperConfig, RobotConfig, SensorConfig
from beyond_the_map.environment import IndoorEnvironment
from beyond_the_map.local_planner import DynamicObstacleDetector, DynamicWindowApproach
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.types import DynamicObstacle, Pose2D, TrackedDynamicCluster, Velocity


def test_dynamic_obstacle_detector_tracks_moving_cluster() -> None:
    grid = np.zeros((60, 60), dtype=np.uint8)
    obs = DynamicObstacle(x=3.0, y=3.0, vx=0.6, vy=0.0, radius=0.25)
    env = IndoorEnvironment(
        width_m=6.0,
        height_m=6.0,
        resolution=0.1,
        static_grid=grid,
        start_pose=Pose2D(1.5, 3.0, 0.0),
        goal_pose=Pose2D(5.0, 3.0, 0.0),
        dynamic_obstacles=[obs],
    )
    sensor_cfg = SensorConfig(num_rays=120, fov_rad=2.0 * math.pi, max_range=6.0, range_noise_std=0.0)
    detector = DynamicObstacleDetector()

    scan1 = env.raycast(env.start_pose, sensor_cfg)
    assert detector.update(scan1, dt=0.1) == []

    env.step(0.1)
    scan2 = env.raycast(env.start_pose, sensor_cfg)
    tracked = detector.update(scan2, dt=0.1)

    assert len(tracked) == 1
    assert tracked[0].vx > 0.2


def test_dwa_steers_toward_target_and_avoids_obstacle() -> None:
    mapper = OccupancyGridMapper(6.0, 6.0, MapperConfig(resolution=0.1, inflation_radius=0.25))
    dwa = DynamicWindowApproach(RobotConfig(), DWAConfig())
    pose = Pose2D(1.0, 3.0, 0.0)
    vel = Velocity(0.3, 0.0)
    target = (4.0, 3.0)

    # Dynamic obstacle directly ahead moving perpendicular
    dyn = [TrackedDynamicCluster(x=2.0, y=3.0, vx=0.0, vy=0.1, radius=0.3)]
    cmd, traj, _ = dwa.compute_velocity(pose, vel, target, mapper, dyn)

    assert traj is not None
    assert cmd.v > 0.0 or abs(cmd.omega) > 0.0
    # Predicted trajectory should stay clear of the dynamic obstacle
    for step_idx, (x, y, _) in enumerate(traj):
        t = (step_idx + 1) * dwa.dwa_cfg.dt
        ox = dyn[0].x + dyn[0].vx * t
        oy = dyn[0].y + dyn[0].vy * t
        assert math.hypot(x - ox, y - oy) > 0.3
