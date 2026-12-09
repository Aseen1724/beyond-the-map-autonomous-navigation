"""End-to-end navigation and OpenCV visualization tests."""

from pathlib import Path
import pytest

from beyond_the_map.config import SimulationConfig
from beyond_the_map.environment import create_scenario
from beyond_the_map.navigator import AutonomousNavigator
from beyond_the_map.visualizer import OpenCVVisualizer


@pytest.mark.parametrize("scenario", ["office", "maze", "dynamic_corridor"])
def test_end_to_end_navigation_reaches_goal_without_collision(scenario: str) -> None:
    cfg = SimulationConfig(scenario=scenario, max_steps=1200, seed=42)
    nav = AutonomousNavigator(config=cfg)
    metrics = nav.run()

    assert metrics.reached_goal, f"{scenario} failed: {metrics.to_dict()}"
    assert metrics.collisions == 0, f"{scenario} had collisions: {metrics.collisions}"
    assert metrics.replans >= 1
    assert metrics.explored_ratio > 0.25
    assert metrics.path_length_m >= metrics.straight_line_dist_m * 0.9


def test_visualizer_exports_frames_and_video(tmp_path: Path) -> None:
    video_path = tmp_path / "nav_test.mp4"
    frames_dir = tmp_path / "frames"
    cfg = SimulationConfig(scenario="dynamic_corridor", max_steps=45, seed=7)
    env = create_scenario(cfg.scenario, resolution=cfg.mapper.resolution)
    vis = OpenCVVisualizer(
        env=env,
        pixels_per_meter=32,
        show_window=False,
        video_path=str(video_path),
        frames_dir=str(frames_dir),
    )
    nav = AutonomousNavigator(config=cfg, env=env, visualizer=vis)
    metrics = nav.run()

    assert metrics.steps == 45 or metrics.reached_goal
    assert video_path.exists() and video_path.stat().st_size > 0
    pngs = list(frames_dir.glob("*.png"))
    assert len(pngs) >= 1
