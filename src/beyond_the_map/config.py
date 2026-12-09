"""Configuration dataclasses for simulator, mapping, planning, and control."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RobotConfig:
    """Kinematic and physical parameters of the mobile robot."""

    radius: float = 0.24
    max_speed: float = 0.72
    min_speed: float = -0.25
    max_yaw_rate: float = 1.8
    max_accel: float = 1.8
    max_yaw_accel: float = 3.5
    v_resolution: float = 0.08
    omega_resolution: float = 0.15


@dataclass
class SensorConfig:
    """2D LiDAR / depth sensor raycasting parameters."""

    num_rays: int = 120
    fov_rad: float = 2.0 * 3.141592653589793  # 360-degree 2D LiDAR
    max_range: float = 6.5
    range_noise_std: float = 0.015


@dataclass
class MapperConfig:
    """Bayesian log-odds occupancy grid mapping parameters."""

    resolution: float = 0.10  # meters per cell
    l_occ: float = 0.75
    l_free: float = -0.55
    l_min: float = -2.5
    l_max: float = 3.0
    occ_threshold: float = 0.40
    free_threshold: float = -0.25
    inflation_radius: float = 0.30


@dataclass
class PlannerConfig:
    """Global A* path planner parameters."""

    allow_diagonal: bool = True
    obstacle_penalty_weight: float = 1.5
    unknown_cost_multiplier: float = 1.35
    allow_unknown: bool = True
    replan_interval_steps: int = 12
    waypoint_lookahead_m: float = 0.75


@dataclass
class DWAConfig:
    """Dynamic Window Approach local controller parameters."""

    predict_time: float = 1.1
    dt: float = 0.1
    heading_weight: float = 0.65
    clearance_weight: float = 1.10
    velocity_weight: float = 0.25
    path_weight: float = 1.10
    dynamic_obstacle_weight: float = 2.20
    dynamic_safety_margin: float = 0.50


@dataclass
class RecoveryConfig:
    """Closed-loop recovery behavior thresholds."""

    stuck_window_steps: int = 25
    min_progress_m: float = 0.12
    oscillation_yaw_threshold: float = 4.2
    rotate_scan_steps: int = 10
    backtrack_steps: int = 6
    backtrack_speed: float = -0.22
    rotate_speed: float = 1.25
    cooldown_steps: int = 10


@dataclass
class SimulationConfig:
    """Top-level configuration aggregating all subsystem configs."""

    scenario: str = "office"
    dt: float = 0.1
    max_steps: int = 1200
    goal_tolerance: float = 0.35
    seed: int = 42
    robot: RobotConfig = field(default_factory=RobotConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    mapper: MapperConfig = field(default_factory=MapperConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    dwa: DWAConfig = field(default_factory=DWAConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
