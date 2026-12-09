"""CLI entrypoint for Beyond the Map autonomous indoor navigation."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from beyond_the_map.config import SimulationConfig
from beyond_the_map.environment import create_scenario
from beyond_the_map.navigator import AutonomousNavigator
from beyond_the_map.visualizer import OpenCVVisualizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beyond-the-map",
        description="Autonomous indoor navigation via real-time occupancy mapping, A* replanning, and DWA.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="office",
        choices=["office", "maze", "dynamic_corridor"],
        help="Indoor environment preset (default: office).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1200,
        help="Maximum simulation steps (default: 1200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sensor noise (default: 42).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live OpenCV visualization window.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional output path to save MP4 navigation video (e.g., outputs/office.mp4).",
    )
    parser.add_argument(
        "--frames-dir",
        type=str,
        default=None,
        help="Optional directory to export periodic PNG frames.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print final navigation metrics as JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SimulationConfig(
        scenario=args.scenario,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    env = create_scenario(cfg.scenario, resolution=cfg.mapper.resolution)

    visualizer: Optional[OpenCVVisualizer] = None
    if args.show or args.video or args.frames_dir:
        visualizer = OpenCVVisualizer(
            env=env,
            show_window=args.show,
            video_path=args.video,
            frames_dir=args.frames_dir,
        )

    navigator = AutonomousNavigator(config=cfg, env=env, visualizer=visualizer)
    metrics = navigator.run()

    if args.json:
        print(json.dumps(metrics.to_dict(), indent=2))
    else:
        d = metrics.to_dict()
        print(
            f"[{d['scenario']}] reached_goal={d['reached_goal']} "
            f"steps={d['steps']} time={d['sim_time_sec']}s "
            f"path={d['path_length_m']}m replans={d['replans']} "
            f"dyn_det={d['dynamic_obstacles_detected']} "
            f"recoveries={d['recovery_triggers']} collisions={d['collisions']} "
            f"explored={d['explored_ratio']*100:.1f}%"
        )

    return 0 if metrics.reached_goal else 1


if __name__ == "__main__":
    raise SystemExit(main())
