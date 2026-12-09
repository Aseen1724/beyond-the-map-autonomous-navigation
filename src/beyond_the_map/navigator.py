"""Closed-loop autonomous navigation pipeline integrating mapping, A*, DWA, and recovery."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from beyond_the_map.config import SimulationConfig
from beyond_the_map.environment import IndoorEnvironment, create_scenario
from beyond_the_map.local_planner import DynamicObstacleDetector, DynamicWindowApproach
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.planner import AStarPlanner
from beyond_the_map.recovery import RecoveryManager
from beyond_the_map.types import (
    NavigationMetrics,
    Pose2D,
    RecoveryMode,
    SensorScan,
    TrackedDynamicCluster,
    Velocity,
)
from beyond_the_map.visualizer import OpenCVVisualizer


class AutonomousNavigator:
    """End-to-end autonomous navigation pipeline in an initially unknown indoor world."""

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        env: Optional[IndoorEnvironment] = None,
        visualizer: Optional[OpenCVVisualizer] = None,
    ) -> None:
        self.config = config or SimulationConfig()
        self.env = env or create_scenario(
            self.config.scenario, resolution=self.config.mapper.resolution
        )
        self.rng = np.random.default_rng(self.config.seed)

        self.mapper = OccupancyGridMapper(
            self.env.width_m, self.env.height_m, self.config.mapper
        )
        self.global_planner = AStarPlanner(self.config.planner)
        self.dynamic_detector = DynamicObstacleDetector()
        self.local_planner = DynamicWindowApproach(self.config.robot, self.config.dwa)
        self.recovery = RecoveryManager(self.config.recovery)
        self.visualizer = visualizer

        self.pose = self.env.start_pose
        self.vel = Velocity(0.0, 0.0)
        self.global_path: List[Tuple[float, float]] = []
        self.trail: List[Tuple[float, float]] = [(self.pose.x, self.pose.y)]

        self.metrics = NavigationMetrics(
            scenario=self.env.name,
            straight_line_dist_m=self.pose.distance_to(self.env.goal_pose),
            final_goal_dist_m=self.pose.distance_to(self.env.goal_pose),
        )

    def run(self) -> NavigationMetrics:
        """Execute closed-loop navigation until goal is reached or max_steps expires."""
        try:
            for _ in range(self.config.max_steps):
                done = self.step()
                if done:
                    break
            else:
                self.metrics.termination_reason = "max_steps_reached"
        finally:
            if self.visualizer is not None:
                self.visualizer.close()

        return self.metrics

    def step(self) -> bool:
        """Execute a single sense-map-plan-act cycle. Returns True if navigation finished."""
        dt = self.config.dt
        self.env.step(dt)

        # 1. Sense
        scan: SensorScan = self.env.raycast(self.pose, self.config.sensor, self.rng)

        # 2. Dynamic obstacle detection
        dynamic_clusters: List[TrackedDynamicCluster] = self.dynamic_detector.update(scan, dt)
        self.metrics.dynamic_obstacles_detected += len(dynamic_clusters)

        # 3. Real-time occupancy grid mapping
        self.mapper.update(self.pose, scan)

        # 4. Adaptive A* replanning
        need_replan = (
            not self.global_path
            or (self.metrics.steps % self.config.planner.replan_interval_steps == 0)
            or self.global_planner.is_path_blocked(self.global_path, self.mapper)
        )
        if need_replan:
            new_path = self.global_planner.plan(self.mapper, self.pose, self.env.goal_pose)
            if new_path:
                self.global_path = new_path
                self.metrics.replans += 1

        # 5. Local target selection & DWA control
        local_target = self.global_planner.select_local_target(
            self.pose, self.global_path, self.config.planner.waypoint_lookahead_m
        )
        dwa_vel, best_traj, _ = self.local_planner.compute_velocity(
            self.pose, self.vel, local_target, self.mapper, dynamic_clusters
        )

        # 6. Closed-loop recovery state machine
        rec_mode, override_vel, force_replan = self.recovery.update(
            self.pose, dwa_vel, self.mapper
        )
        self.metrics.recovery_triggers = self.recovery.trigger_count

        if force_replan:
            new_path = self.global_planner.plan(self.mapper, self.pose, self.env.goal_pose)
            if new_path:
                self.global_path = new_path
                self.metrics.replans += 1

        nearby_dynamic = any(
            math.hypot(c.x - self.pose.x, c.y - self.pose.y) < 0.85
            for c in dynamic_clusters
        )
        if (
            rec_mode == RecoveryMode.ROTATE_SCAN
            and nearby_dynamic
            and (abs(dwa_vel.v) > 1e-3 or abs(dwa_vel.omega) > 1e-3)
        ):
            cmd_vel = dwa_vel
        else:
            cmd_vel = override_vel if override_vel is not None else dwa_vel

        # 7. Integrate kinematics safely
        next_theta = math.atan2(
            math.sin(self.pose.theta + cmd_vel.omega * dt),
            math.cos(self.pose.theta + cmd_vel.omega * dt),
        )
        next_x = self.pose.x + cmd_vel.v * math.cos(next_theta) * dt
        next_y = self.pose.y + cmd_vel.v * math.sin(next_theta) * dt
        candidate_pose = Pose2D(next_x, next_y, next_theta)

        if self.env.check_collision(candidate_pose, self.config.robot.radius):
            self.metrics.collisions += 1
            # Keep position safe, allow rotation so recovery can turn away
            self.pose = Pose2D(self.pose.x, self.pose.y, next_theta)
            self.vel = Velocity(0.0, cmd_vel.omega)
        else:
            step_dist = self.pose.distance_to(candidate_pose)
            self.metrics.path_length_m += step_dist
            self.pose = candidate_pose
            self.vel = cmd_vel
            self.trail.append((self.pose.x, self.pose.y))

        self.metrics.steps += 1
        self.metrics.sim_time_sec = self.metrics.steps * dt
        self.metrics.explored_ratio = self.mapper.explored_ratio()
        goal_dist = self.pose.distance_to(self.env.goal_pose)
        self.metrics.final_goal_dist_m = goal_dist

        if goal_dist <= self.config.goal_tolerance:
            self.metrics.reached_goal = True
            self.metrics.termination_reason = "goal_reached"

        if self.visualizer is not None:
            self.visualizer.render_frame(
                pose=self.pose,
                robot_radius=self.config.robot.radius,
                mapper=self.mapper,
                scan=scan,
                global_path=self.global_path,
                local_target=local_target,
                best_traj=best_traj,
                trail=self.trail,
                dynamic_clusters=dynamic_clusters,
                recovery_mode=rec_mode,
                metrics=self.metrics,
            )

        return self.metrics.reached_goal
