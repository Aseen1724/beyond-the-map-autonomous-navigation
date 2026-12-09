"""Global A* path planner on the discovered occupancy grid."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from beyond_the_map.config import PlannerConfig
from beyond_the_map.mapper import OccupancyGridMapper
from beyond_the_map.types import CellState, Pose2D


class AStarPlanner:
    """8-connected A* planner with clearance-aware cost and unknown-space weighting."""

    def __init__(self, config: PlannerConfig) -> None:
        self.config = config
        if config.allow_diagonal:
            self._motions = [
                (1, 0, 1.0),
                (-1, 0, 1.0),
                (0, 1, 1.0),
                (0, -1, 1.0),
                (1, 1, math.sqrt(2.0)),
                (1, -1, math.sqrt(2.0)),
                (-1, 1, math.sqrt(2.0)),
                (-1, -1, math.sqrt(2.0)),
            ]
        else:
            self._motions = [
                (1, 0, 1.0),
                (-1, 0, 1.0),
                (0, 1, 1.0),
                (0, -1, 1.0),
            ]

    @staticmethod
    def _heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        # Octile distance (admissible for 8-connected grids)
        return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)

    def plan(
        self,
        mapper: OccupancyGridMapper,
        start: Pose2D,
        goal: Pose2D,
    ) -> List[Tuple[float, float]]:
        """Compute a collision-free world-coordinate path from `start` to `goal`."""
        sx, sy = mapper.world_to_grid(start.x, start.y)
        gx, gy = mapper.world_to_grid(goal.x, goal.y)

        start_cell = (sx, sy)
        goal_cell = (gx, gy)

        if start_cell == goal_cell:
            return [(goal.x, goal.y)]

        # If goal is currently marked occupied, snap to nearest free/unknown cell
        if mapper.inflated_occupied[gy, gx]:
            snapped = self._nearest_navigable_cell(mapper, goal_cell)
            if snapped is not None:
                goal_cell = snapped

        start_inflated = bool(mapper.inflated_occupied[sy, sx])
        w, h = mapper.width_cells, mapper.height_cells

        open_heap: List[Tuple[float, int, Tuple[int, int]]] = []
        counter = 0
        heapq.heappush(open_heap, (self._heuristic(start_cell, goal_cell), counter, start_cell))

        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start_cell: 0.0}
        closed = set()

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_cell:
                return self._reconstruct_path(mapper, came_from, current, goal)

            closed.add(current)
            cx, cy = current
            cur_dist = float(mapper.distance_field_m[cy, cx])

            for dx, dy, step_cost in self._motions:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                nxt = (nx, ny)
                if nxt in closed:
                    continue

                cell_state = mapper.grid[ny, nx]
                if cell_state == CellState.OCCUPIED.value:
                    continue
                if not self.config.allow_unknown and cell_state == CellState.UNKNOWN.value:
                    continue

                next_dist = float(mapper.distance_field_m[ny, nx])
                if mapper.inflated_occupied[ny, nx]:
                    # Allow escaping if robot started inside an inflated zone,
                    # as long as we move toward higher clearance.
                    if not (start_inflated and next_dist > cur_dist):
                        continue

                # Prevent diagonal corner-cutting across occupied cells
                if dx != 0 and dy != 0:
                    if (
                        mapper.grid[cy, nx] == CellState.OCCUPIED.value
                        or mapper.grid[ny, cx] == CellState.OCCUPIED.value
                    ):
                        continue

                cost = step_cost
                if cell_state == CellState.UNKNOWN.value:
                    cost *= self.config.unknown_cost_multiplier

                if next_dist < 0.65:
                    cost += self.config.obstacle_penalty_weight * ((0.65 - next_dist) / 0.65)

                tentative_g = g_score[current] + cost
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    f_score = tentative_g + self._heuristic(nxt, goal_cell)
                    counter += 1
                    heapq.heappush(open_heap, (f_score, counter, nxt))

        return []

    def _nearest_navigable_cell(
        self, mapper: OccupancyGridMapper, cell: Tuple[int, int], max_radius: int = 12
    ) -> Optional[Tuple[int, int]]:
        cx, cy = cell
        best_cell: Optional[Tuple[int, int]] = None
        best_d2 = float("inf")
        for r in range(1, max_radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < mapper.width_cells and 0 <= ny < mapper.height_cells:
                        if not mapper.inflated_occupied[ny, nx] and mapper.grid[ny, nx] != CellState.OCCUPIED.value:
                            d2 = dx * dx + dy * dy
                            if d2 < best_d2:
                                best_d2 = d2
                                best_cell = (nx, ny)
            if best_cell is not None:
                return best_cell
        return None

    def _reconstruct_path(
        self,
        mapper: OccupancyGridMapper,
        came_from: Dict[Tuple[int, int], Tuple[int, int]],
        current: Tuple[int, int],
        goal: Pose2D,
    ) -> List[Tuple[float, float]]:
        cells = [current]
        while current in came_from:
            current = came_from[current]
            cells.append(current)
        cells.reverse()

        waypoints = [mapper.grid_to_world(gx, gy) for gx, gy in cells]
        if waypoints:
            waypoints[-1] = (goal.x, goal.y)
        return waypoints

    @staticmethod
    def is_path_blocked(
        path: List[Tuple[float, float]],
        mapper: OccupancyGridMapper,
        lookahead_points: int = 25,
    ) -> bool:
        """Return True if upcoming waypoints intersect newly discovered obstacles."""
        if not path:
            return True
        for wx, wy in path[:lookahead_points]:
            gx, gy = mapper.world_to_grid(wx, wy)
            if mapper.grid[gy, gx] == CellState.OCCUPIED.value or mapper.inflated_occupied[gy, gx]:
                return True
        return False

    @staticmethod
    def select_local_target(
        pose: Pose2D,
        path: List[Tuple[float, float]],
        lookahead_m: float,
    ) -> Tuple[float, float]:
        """Select a local carrot waypoint along `path` at `lookahead_m` ahead of `pose`."""
        if not path:
            return (pose.x, pose.y)

        # Find closest point on path
        dists = [math.hypot(px - pose.x, py - pose.y) for px, py in path]
        closest_idx = int(np.argmin(dists))

        for idx in range(closest_idx, len(path)):
            px, py = path[idx]
            if math.hypot(px - pose.x, py - pose.y) >= lookahead_m:
                return (px, py)
        return path[-1]
