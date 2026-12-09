"""Tests for AStarPlanner pathfinding and obstacle blocking checks."""

import numpy as np

from beyond_the_map.config import MapperConfig, PlannerConfig
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.planner import AStarPlanner
from beyond_the_map.types import Pose2D


def test_astar_plans_around_wall() -> None:
    mapper = OccupancyGridMapper(6.0, 6.0, MapperConfig(resolution=0.1, inflation_radius=0.25))
    # Insert a vertical barrier at x=3.0m from y=0.5m to y=4.5m
    gx = int(3.0 / 0.1)
    mapper.log_odds[5:45, gx] = 3.5
    mapper._refresh_layers()

    planner = AStarPlanner(PlannerConfig())
    start = Pose2D(1.5, 2.5, 0.0)
    goal = Pose2D(4.5, 2.5, 0.0)
    path = planner.plan(mapper, start, goal)

    assert len(path) > 10
    assert path[-1] == (goal.x, goal.y)
    # Path must go around the top gap (y > 4.5) or bottom gap (y < 0.5)
    assert any(y > 4.5 or y < 0.5 for _, y in path)
    # Path must not enter occupied cells
    for wx, wy in path:
        cx, cy = mapper.world_to_grid(wx, wy)
        assert not mapper.inflated_occupied[cy, cx]


def test_is_path_blocked_detects_new_obstacle() -> None:
    mapper = OccupancyGridMapper(5.0, 5.0, MapperConfig(resolution=0.1, inflation_radius=0.2))
    planner = AStarPlanner(PlannerConfig())
    path = planner.plan(mapper, Pose2D(1.0, 2.5, 0.0), Pose2D(4.0, 2.5, 0.0))
    assert not planner.is_path_blocked(path, mapper)

    # Place obstacle directly on midpoint of path
    mid_x, mid_y = path[len(path) // 3]
    gx, gy = mapper.world_to_grid(mid_x, mid_y)
    mapper.log_odds[gy, gx] = 3.5
    mapper._refresh_layers()
    assert planner.is_path_blocked(path, mapper)
