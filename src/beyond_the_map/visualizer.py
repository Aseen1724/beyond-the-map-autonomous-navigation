"""OpenCV visualization, frame export, and MP4 video recording."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from beyond_the_map.environment import IndoorEnvironment
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.types import (
    CellState,
    NavigationMetrics,
    Pose2D,
    RecoveryMode,
    SensorScan,
    TrackedDynamicCluster,
)


class OpenCVVisualizer:
    """Renders side-by-side ground truth and real-time discovered occupancy map."""

    def __init__(
        self,
        env: IndoorEnvironment,
        pixels_per_meter: int = 48,
        show_window: bool = False,
        video_path: Optional[str] = None,
        frames_dir: Optional[str] = None,
        fps: int = 15,
    ) -> None:
        self.env = env
        self.ppm = pixels_per_meter
        self.show_window = show_window
        self.panel_w = int(round(env.width_m * pixels_per_meter))
        self.panel_h = int(round(env.height_m * pixels_per_meter))
        self.hud_h = 56
        self.gap = 12
        self.canvas_w = self.panel_w * 2 + self.gap
        self.canvas_h = self.panel_h + self.hud_h

        self._writer: Optional[cv2.VideoWriter] = None
        if video_path:
            out_path = Path(video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(out_path), fourcc, fps, (self.canvas_w, self.canvas_h)
            )

        self._frames_dir: Optional[Path] = None
        if frames_dir:
            self._frames_dir = Path(frames_dir)
            self._frames_dir.mkdir(parents=True, exist_ok=True)

    def _w2p(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world meters (origin bottom-left) to image pixels (origin top-left)."""
        px = int(round(x * self.ppm))
        py = int(round(self.panel_h - y * self.ppm))
        return px, py

    def render_frame(
        self,
        pose: Pose2D,
        robot_radius: float,
        mapper: OccupancyGridMapper,
        scan: Optional[SensorScan],
        global_path: List[Tuple[float, float]],
        local_target: Optional[Tuple[float, float]],
        best_traj: Optional[np.ndarray],
        trail: List[Tuple[float, float]],
        dynamic_clusters: List[TrackedDynamicCluster],
        recovery_mode: RecoveryMode,
        metrics: NavigationMetrics,
    ) -> np.ndarray:
        """Render a complete BGR visualization frame."""
        left = self._render_ground_truth(pose, robot_radius, scan, trail)
        right = self._render_discovered_map(
            pose,
            robot_radius,
            mapper,
            global_path,
            local_target,
            best_traj,
            trail,
            dynamic_clusters,
        )

        canvas = np.full((self.canvas_h, self.canvas_w, 3), 26, dtype=np.uint8)
        canvas[: self.panel_h, : self.panel_w] = left
        canvas[: self.panel_h, self.panel_w + self.gap :] = right

        self._draw_titles(canvas)
        self._draw_hud(canvas, recovery_mode, metrics)

        if self._writer is not None:
            self._writer.write(canvas)
        if self._frames_dir is not None and (metrics.steps % 20 == 0 or metrics.reached_goal):
            frame_file = self._frames_dir / f"frame_{metrics.steps:04d}.png"
            cv2.imwrite(str(frame_file), canvas)
        if self.show_window:
            cv2.imshow("Beyond the Map - Autonomous Navigation", canvas)
            cv2.waitKey(1)

        return canvas

    def _render_ground_truth(
        self,
        pose: Pose2D,
        robot_radius: float,
        scan: Optional[SensorScan],
        trail: List[Tuple[float, float]],
    ) -> np.ndarray:
        # Flip vertically so world y=0 is at the bottom
        gt = np.flipud(self.env.static_grid)
        panel = np.full((gt.shape[0], gt.shape[1], 3), 242, dtype=np.uint8)
        panel[gt > 0] = (45, 50, 58)
        panel = cv2.resize(panel, (self.panel_w, self.panel_h), interpolation=cv2.INTER_NEAREST)

        # LiDAR rays
        if scan is not None:
            rx, ry = self._w2p(pose.x, pose.y)
            for i in range(0, len(scan.endpoints_world), 2):
                ex, ey = scan.endpoints_world[i]
                px, py = self._w2p(float(ex), float(ey))
                color = (180, 225, 195) if scan.hits[i] else (225, 235, 225)
                cv2.line(panel, (rx, ry), (px, py), color, 1, cv2.LINE_AA)

        # Dynamic obstacles
        for obs in self.env.dynamic_obstacles:
            ox, oy = self._w2p(obs.x, obs.y)
            r_px = max(4, int(round(obs.radius * self.ppm)))
            cv2.circle(panel, (ox, oy), r_px, (55, 65, 220), -1, cv2.LINE_AA)
            cv2.circle(panel, (ox, oy), r_px, (25, 25, 120), 2, cv2.LINE_AA)

        self._draw_trail(panel, trail)
        self._draw_goal(panel, self.env.goal_pose)
        self._draw_robot(panel, pose, robot_radius)
        return panel

    def _render_discovered_map(
        self,
        pose: Pose2D,
        robot_radius: float,
        mapper: OccupancyGridMapper,
        global_path: List[Tuple[float, float]],
        local_target: Optional[Tuple[float, float]],
        best_traj: Optional[np.ndarray],
        trail: List[Tuple[float, float]],
        dynamic_clusters: List[TrackedDynamicCluster],
    ) -> np.ndarray:
        grid = np.flipud(mapper.grid)
        inflated = np.flipud(mapper.inflated_occupied)

        panel = np.full((grid.shape[0], grid.shape[1], 3), 72, dtype=np.uint8)
        panel[grid == CellState.UNKNOWN.value] = (68, 74, 84)
        panel[grid == CellState.FREE.value] = (238, 241, 245)
        panel[inflated & (grid != CellState.OCCUPIED.value)] = (195, 215, 240)
        panel[grid == CellState.OCCUPIED.value] = (32, 36, 44)
        panel = cv2.resize(panel, (self.panel_w, self.panel_h), interpolation=cv2.INTER_NEAREST)

        # Global A* path
        if len(global_path) >= 2:
            pts = np.array([self._w2p(x, y) for x, y in global_path], dtype=np.int32)
            cv2.polylines(panel, [pts], False, (210, 165, 35), 2, cv2.LINE_AA)

        # DWA predicted trajectory
        if best_traj is not None and len(best_traj) >= 2:
            t_pts = np.array([self._w2p(float(x), float(y)) for x, y, _ in best_traj], dtype=np.int32)
            cv2.polylines(panel, [t_pts], False, (60, 190, 75), 2, cv2.LINE_AA)

        # Local target carrot
        if local_target is not None:
            lx, ly = self._w2p(local_target[0], local_target[1])
            cv2.circle(panel, (lx, ly), 5, (200, 60, 210), -1, cv2.LINE_AA)

        # Detected dynamic clusters + velocity vectors
        for c in dynamic_clusters:
            cx, cy = self._w2p(c.x, c.y)
            r_px = max(4, int(round(c.radius * self.ppm)))
            cv2.circle(panel, (cx, cy), r_px, (40, 60, 235), 2, cv2.LINE_AA)
            vx_p, vy_p = self._w2p(c.x + c.vx * 0.6, c.y + c.vy * 0.6)
            cv2.arrowedLine(panel, (cx, cy), (vx_p, vy_p), (40, 60, 235), 2, tipLength=0.3)

        self._draw_trail(panel, trail)
        self._draw_goal(panel, self.env.goal_pose)
        self._draw_robot(panel, pose, robot_radius)
        return panel

    def _draw_trail(self, panel: np.ndarray, trail: List[Tuple[float, float]]) -> None:
        if len(trail) >= 2:
            pts = np.array([self._w2p(x, y) for x, y in trail], dtype=np.int32)
            cv2.polylines(panel, [pts], False, (220, 120, 40), 2, cv2.LINE_AA)

    def _draw_goal(self, panel: np.ndarray, goal: Pose2D) -> None:
        gx, gy = self._w2p(goal.x, goal.y)
        cv2.circle(panel, (gx, gy), 9, (40, 175, 65), -1, cv2.LINE_AA)
        cv2.circle(panel, (gx, gy), 11, (20, 110, 35), 2, cv2.LINE_AA)

    def _draw_robot(self, panel: np.ndarray, pose: Pose2D, robot_radius: float) -> None:
        rx, ry = self._w2p(pose.x, pose.y)
        r_px = max(5, int(round(robot_radius * self.ppm)))
        cv2.circle(panel, (rx, ry), r_px, (230, 140, 30), -1, cv2.LINE_AA)
        cv2.circle(panel, (rx, ry), r_px, (110, 60, 10), 2, cv2.LINE_AA)
        hx = pose.x + robot_radius * 1.15 * math.cos(pose.theta)
        hy = pose.y + robot_radius * 1.15 * math.sin(pose.theta)
        hpx, hpy = self._w2p(hx, hy)
        cv2.line(panel, (rx, ry), (hpx, hpy), (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_titles(self, canvas: np.ndarray) -> None:
        cv2.putText(
            canvas,
            "Ground Truth World + LiDAR",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Real-Time Occupancy Map + A* / DWA",
            (self.panel_w + self.gap + 12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

    def _draw_hud(
        self,
        canvas: np.ndarray,
        recovery_mode: RecoveryMode,
        metrics: NavigationMetrics,
    ) -> None:
        y0 = self.panel_h + 22
        y1 = self.panel_h + 44
        line1 = (
            f"Scenario: {metrics.scenario} | Step: {metrics.steps} | "
            f"Time: {metrics.sim_time_sec:.1f}s | Path: {metrics.path_length_m:.2f}m | "
            f"Explored: {metrics.explored_ratio * 100:.1f}%"
        )
        line2 = (
            f"Replans: {metrics.replans} | DynDet: {metrics.dynamic_obstacles_detected} | "
            f"Recoveries: {metrics.recovery_triggers} ({recovery_mode.value}) | "
            f"Collisions: {metrics.collisions}"
        )
        cv2.putText(
            canvas, line1, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 230, 240), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, line2, (12, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 210, 255), 1, cv2.LINE_AA
        )

    def close(self) -> None:
        """Release video writer and OpenCV windows."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.show_window:
            cv2.destroyAllWindows()
