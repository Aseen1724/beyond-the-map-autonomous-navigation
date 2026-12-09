"""Dynamic Window Approach (DWA) local planner and dynamic obstacle detector."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from beyond_the_map.config import DWAConfig, RobotConfig
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.types import (
    Pose2D,
    SensorScan,
    TrackedDynamicCluster,
    Velocity,
)


class DynamicObstacleDetector:
    """Detects and tracks moving obstacle clusters across consecutive LiDAR scans."""

    def __init__(
        self,
        cluster_eps_m: float = 0.30,
        match_radius_m: float = 0.50,
        min_moving_speed_mps: float = 0.24,
        max_cluster_diameter_m: float = 0.75,
    ) -> None:
        self.cluster_eps_m = cluster_eps_m
        self.match_radius_m = match_radius_m
        self.min_moving_speed_mps = min_moving_speed_mps
        self.max_cluster_diameter_m = max_cluster_diameter_m
        self._prev_clusters: List[Tuple[float, float, float]] = []

    def update(self, scan: SensorScan, dt: float) -> List[TrackedDynamicCluster]:
        """Cluster scan hits, match with previous frame, and return moving obstacles."""
        hit_pts = scan.endpoints_world[scan.hits]
        if len(hit_pts) == 0 or dt <= 1e-6:
            self._prev_clusters = []
            return []

        clusters = self._cluster_points(hit_pts)
        tracked: List[TrackedDynamicCluster] = []

        for cx, cy, rad in clusters:
            if rad * 2.0 > self.max_cluster_diameter_m:
                continue
            best_dist = float("inf")
            best_prev: Optional[Tuple[float, float, float]] = None
            for px, py, prad in self._prev_clusters:
                d = math.hypot(cx - px, cy - py)
                if d < self.match_radius_m and d < best_dist:
                    best_dist = d
                    best_prev = (px, py, prad)

            if best_prev is not None:
                vx = (cx - best_prev[0]) / dt
                vy = (cy - best_prev[1]) / dt
                speed = math.hypot(vx, vy)
                if self.min_moving_speed_mps <= speed <= 2.5:
                    tracked.append(
                        TrackedDynamicCluster(
                            x=cx,
                            y=cy,
                            vx=vx,
                            vy=vy,
                            radius=max(0.26, min(0.48, rad + 0.08)),
                            confidence=min(1.0, speed / 0.5),
                        )
                    )

        self._prev_clusters = clusters
        return tracked

    def _cluster_points(self, pts: np.ndarray) -> List[Tuple[float, float, float]]:
        """Greedy Euclidean clustering of 2D LiDAR hit points."""
        n = len(pts)
        visited = np.zeros(n, dtype=bool)
        clusters: List[Tuple[float, float, float]] = []
        eps_sq = self.cluster_eps_m * self.cluster_eps_m

        for i in range(n):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            member_indices = [i]

            while queue:
                idx = queue.pop()
                diffs = pts - pts[idx]
                d2 = diffs[:, 0] ** 2 + diffs[:, 1] ** 2
                neighbors = np.flatnonzero((d2 <= eps_sq) & (~visited))
                for nb in neighbors:
                    visited[nb] = True
                    queue.append(int(nb))
                    member_indices.append(int(nb))

            if len(member_indices) >= 2:
                members = pts[member_indices]
                cx = float(np.mean(members[:, 0]))
                cy = float(np.mean(members[:, 1]))
                rad = float(np.max(np.hypot(members[:, 0] - cx, members[:, 1] - cy)))
                clusters.append((cx, cy, max(0.12, rad)))

        return clusters


class DynamicWindowApproach:
    """DWA local velocity/heading controller with static & dynamic obstacle avoidance."""

    def __init__(self, robot_cfg: RobotConfig, dwa_cfg: DWAConfig) -> None:
        self.robot_cfg = robot_cfg
        self.dwa_cfg = dwa_cfg

    def compute_velocity(
        self,
        pose: Pose2D,
        vel: Velocity,
        target: Tuple[float, float],
        mapper: OccupancyGridMapper,
        dynamic_obstacles: Optional[List[TrackedDynamicCluster]] = None,
    ) -> Tuple[Velocity, Optional[np.ndarray], List[np.ndarray]]:
        """Select optimal (v, omega) within the dynamic window."""
        dw = self._dynamic_window(vel)
        v_samples = np.arange(
            dw[0], dw[1] + 1e-6, self.robot_cfg.v_resolution, dtype=np.float64
        )
        w_samples = np.arange(
            dw[2], dw[3] + 1e-6, self.robot_cfg.omega_resolution, dtype=np.float64
        )
        if len(v_samples) == 0:
            v_samples = np.array([0.0])
        if len(w_samples) == 0:
            w_samples = np.array([0.0])

        best_score = -float("inf")
        best_vel = Velocity(0.0, 0.0)
        best_traj: Optional[np.ndarray] = None
        all_trajs: List[np.ndarray] = []

        fallback_clearance = -float("inf")
        fallback_vel = Velocity(0.0, 0.0)
        fallback_traj: Optional[np.ndarray] = None

        dyn_list = dynamic_obstacles or []
        tx, ty = target

        for v in v_samples:
            for omega in w_samples:
                # Skip near-zero motion unless rotating in place
                if abs(v) < 0.03 and abs(omega) < 0.10:
                    continue

                traj = self._predict_trajectory(pose, float(v), float(omega))
                all_trajs.append(traj)

                static_clearance = self._min_static_clearance(traj, mapper)
                if static_clearance <= self.robot_cfg.radius + 0.02:
                    continue

                dyn_clearance = self._min_dynamic_clearance(traj, dyn_list)
                if dyn_clearance > fallback_clearance:
                    fallback_clearance = dyn_clearance
                    fallback_vel = Velocity(float(v), float(omega))
                    fallback_traj = traj

                if dyn_clearance <= self.robot_cfg.radius + 0.03:
                    continue

                end_x, end_y, end_theta = traj[-1]
                target_angle = math.atan2(ty - end_y, tx - end_x)
                angle_diff = abs(math.atan2(math.sin(target_angle - end_theta), math.cos(target_angle - end_theta)))
                heading_score = 1.0 - (angle_diff / math.pi)

                dist_to_target = math.hypot(tx - end_x, ty - end_y)
                path_score = 1.0 / (1.0 + dist_to_target)

                clearance_score = min(1.0, static_clearance / 1.0)
                vel_score = max(0.0, float(v)) / max(1e-6, self.robot_cfg.max_speed)

                dyn_penalty = 0.0
                if dyn_clearance < self.robot_cfg.radius + self.dwa_cfg.dynamic_safety_margin:
                    dyn_penalty = (
                        self.robot_cfg.radius + self.dwa_cfg.dynamic_safety_margin - dyn_clearance
                    ) / self.dwa_cfg.dynamic_safety_margin

                score = (
                    self.dwa_cfg.heading_weight * heading_score
                    + self.dwa_cfg.path_weight * path_score
                    + self.dwa_cfg.clearance_weight * clearance_score
                    + self.dwa_cfg.velocity_weight * vel_score
                    - self.dwa_cfg.dynamic_obstacle_weight * dyn_penalty
                )

                if score > best_score:
                    best_score = score
                    best_vel = Velocity(float(v), float(omega))
                    best_traj = traj

        if best_traj is None and fallback_traj is not None:
            return fallback_vel, fallback_traj, all_trajs

        return best_vel, best_traj, all_trajs

    def _dynamic_window(self, vel: Velocity) -> Tuple[float, float, float, float]:
        dt = self.dwa_cfg.dt
        r = self.robot_cfg
        v_min = max(r.min_speed, vel.v - r.max_accel * dt)
        v_max = min(r.max_speed, vel.v + r.max_accel * dt)
        w_min = max(-r.max_yaw_rate, vel.omega - r.max_yaw_accel * dt)
        w_max = min(r.max_yaw_rate, vel.omega + r.max_yaw_accel * dt)
        return (v_min, v_max, w_min, w_max)

    def _predict_trajectory(self, pose: Pose2D, v: float, omega: float) -> np.ndarray:
        dt = self.dwa_cfg.dt
        steps = max(2, int(round(self.dwa_cfg.predict_time / dt)))
        traj = np.empty((steps, 3), dtype=np.float64)
        x, y, theta = pose.x, pose.y, pose.theta
        for i in range(steps):
            theta += omega * dt
            x += v * math.cos(theta) * dt
            y += v * math.sin(theta) * dt
            traj[i] = (x, y, theta)
        return traj

    @staticmethod
    def _min_static_clearance(traj: np.ndarray, mapper: OccupancyGridMapper) -> float:
        min_dist = float("inf")
        for x, y, _ in traj:
            if (
                x < 0.0
                or x >= mapper.width_m
                or y < 0.0
                or y >= mapper.height_m
            ):
                return 0.0
            gx, gy = mapper.world_to_grid(float(x), float(y))
            d = float(mapper.distance_field_m[gy, gx])
            if d < min_dist:
                min_dist = d
        return min_dist

    def _min_dynamic_clearance(
        self, traj: np.ndarray, dynamic_obstacles: List[TrackedDynamicCluster]
    ) -> float:
        if not dynamic_obstacles:
            return float("inf")
        min_dist = float("inf")
        dt = self.dwa_cfg.dt
        for step_idx, (x, y, _) in enumerate(traj):
            t = (step_idx + 1) * dt
            for obs in dynamic_obstacles:
                ox = obs.x + obs.vx * t
                oy = obs.y + obs.vy * t
                d = math.hypot(float(x) - ox, float(y) - oy) - obs.radius
                if d < min_dist:
                    min_dist = d
        return min_dist
