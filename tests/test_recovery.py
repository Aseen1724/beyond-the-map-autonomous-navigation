"""Tests for RecoveryManager stuck/oscillation detection and state transitions."""

from beyond_the_map.config import MapperConfig, RecoveryConfig
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.recovery import RecoveryManager
from beyond_the_map.types import Pose2D, RecoveryMode, Velocity


def test_recovery_state_machine_cycle() -> None:
    cfg = RecoveryConfig(
        stuck_window_steps=5,
        min_progress_m=0.15,
        rotate_scan_steps=3,
        backtrack_steps=2,
        cooldown_steps=4,
    )
    mgr = RecoveryManager(cfg)
    mapper = OccupancyGridMapper(5.0, 5.0, MapperConfig(resolution=0.1))
    stuck_pose = Pose2D(2.0, 2.0, 0.0)

    # Feed identical pose for stuck_window_steps -> should trigger ROTATE_SCAN
    mode = RecoveryMode.NORMAL
    for _ in range(5):
        mode, vel, force_replan = mgr.update(stuck_pose, Velocity(0.0, 0.0), mapper)

    assert mode == RecoveryMode.ROTATE_SCAN
    assert mgr.trigger_count == 1
    assert vel is not None and vel.v == 0.0 and abs(vel.omega) > 0.0
    assert not force_replan

    # Advance through ROTATE_SCAN -> BACKTRACK -> FORCE_REPLAN -> NORMAL
    modes_seen = [mode]
    replan_seen = False
    for _ in range(10):
        mode, vel, force_replan = mgr.update(stuck_pose, Velocity(0.0, 0.0), mapper)
        modes_seen.append(mode)
        if force_replan:
            replan_seen = True

    assert RecoveryMode.BACKTRACK in modes_seen
    assert RecoveryMode.FORCE_REPLAN in modes_seen
    assert replan_seen
