"""Closed-loop recovery behaviors for stuck/oscillation handling."""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Optional, Tuple

from beyond_the_map.config import RecoveryConfig
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.types import Pose2D, RecoveryMode, Velocity


class RecoveryManager:
    """Detects navigation stalls/oscillations and executes closed-loop recovery."""

    def __init__(self, config: RecoveryConfig) -> None:
        self.config = config
        self.mode: RecoveryMode = RecoveryMode.NORMAL
        self._pose_history: Deque[Pose2D] = deque(maxlen=config.stuck_window_steps)
        self._mode_steps_remaining: int = 0
        self._cooldown_remaining: int = 0
        self._rotate_dir: float = 1.0
        self.trigger_count: int = 0

    def reset(self) -> None:
        """Reset recovery state and pose history."""
        self.mode = RecoveryMode.NORMAL
        self._pose_history.clear()
        self._mode_steps_remaining = 0
        self._cooldown_remaining = 0
        self.trigger_count = 0

    def update(
        self,
        pose: Pose2D,
        dwa_vel: Velocity,
        mapper: OccupancyGridMapper,
    ) -> Tuple[RecoveryMode, Optional[Velocity], bool]:
        """Evaluate robot progress and return (mode, override_velocity, force_replan)."""
        self._pose_history.append(pose)

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        if self.mode == RecoveryMode.ROTATE_SCAN:
            self._mode_steps_remaining -= 1
            if self._mode_steps_remaining <= 0:
                self.mode = RecoveryMode.BACKTRACK
                self._mode_steps_remaining = self.config.backtrack_steps
                mapper.clear_local_window(pose, radius_m=0.55)
            return (
                self.mode,
                Velocity(0.0, self._rotate_dir * self.config.rotate_speed),
                False,
            )

        if self.mode == RecoveryMode.BACKTRACK:
            self._mode_steps_remaining -= 1
            if self._mode_steps_remaining <= 0:
                self.mode = RecoveryMode.FORCE_REPLAN
            # Check if rear is clear before reversing
            rear_clear = True
            for d in (0.18, 0.35):
                rear_x = pose.x - d * math.cos(pose.theta)
                rear_y = pose.y - d * math.sin(pose.theta)
                gx, gy = mapper.world_to_grid(rear_x, rear_y)
                if float(mapper.distance_field_m[gy, gx]) <= 0.32:
                    rear_clear = False
                    break
            v_cmd = self.config.backtrack_speed if rear_clear else 0.0
            return (self.mode, Velocity(v_cmd, 0.25 * self._rotate_dir), False)

        if self.mode == RecoveryMode.FORCE_REPLAN:
            self.mode = RecoveryMode.NORMAL
            self._cooldown_remaining = self.config.cooldown_steps
            self._pose_history.clear()
            return (RecoveryMode.FORCE_REPLAN, None, True)

        # NORMAL mode: check for stuck or oscillation
        if self._cooldown_remaining == 0 and self._should_trigger(dwa_vel):
            self.trigger_count += 1
            self._rotate_dir = -self._rotate_dir
            self.mode = RecoveryMode.ROTATE_SCAN
            self._mode_steps_remaining = self.config.rotate_scan_steps
            return (
                self.mode,
                Velocity(0.0, self._rotate_dir * self.config.rotate_speed),
                False,
            )

        return (RecoveryMode.NORMAL, None, False)

    def _should_trigger(self, dwa_vel: Velocity) -> bool:
        if len(self._pose_history) < self.config.stuck_window_steps:
            return False

        oldest = self._pose_history[0]
        newest = self._pose_history[-1]
        net_disp = oldest.distance_to(newest)

        # Stuck condition: minimal net progress or repeated zero DWA velocity
        if net_disp < self.config.min_progress_m:
            return True

        # Oscillation condition: large cumulative yaw rotation with little progress
        total_dyaw = 0.0
        prev = oldest
        for p in list(self._pose_history)[1:]:
            dyaw = abs(math.atan2(math.sin(p.theta - prev.theta), math.cos(p.theta - prev.theta)))
            total_dyaw += dyaw
            prev = p

        if (
            total_dyaw > self.config.oscillation_yaw_threshold
            and net_disp < self.config.min_progress_m * 1.8
        ):
            return True

        if abs(dwa_vel.v) < 1e-3 and abs(dwa_vel.omega) < 1e-3 and net_disp < self.config.min_progress_m * 2.0:
            return True

        return False
