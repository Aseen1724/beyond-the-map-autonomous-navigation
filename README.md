# Beyond the Map: Autonomous Navigation in Unfamiliar Indoor Environments

An autonomous indoor navigation pipeline in Python that builds real-time probabilistic occupancy maps from simulated 2D LiDAR sensor streams, plans collision-free global paths with A*, executes local obstacle avoidance using the Dynamic Window Approach (DWA) with moving-obstacle tracking, and recovers from stalls or oscillations via a closed-loop recovery state machine—without any prior floorplan.

---

## Key Capabilities

- **Unknown-Environment Indoor Simulator**: Procedural indoor presets (`office`, `maze`, `dynamic_corridor`) with walls, rooms, doorways, pillars, and patrolling dynamic obstacles, sensed via vectorized 2D LiDAR raycasting.
- **Real-Time Bayesian Occupancy Mapping**: Log-odds occupancy grid updates using Bresenham raytracing, `UNKNOWN / FREE / OCCUPIED` state classification, and Euclidean distance-field inflation (`cv2.distanceTransform`).
- **Adaptive Global A\* Replanning**: 8-connected A* search over the discovered map with octile heuristic, clearance-aware obstacle penalties, unknown-space exploration weighting, and automatic replanning when newly sensed obstacles block the active path.
- **DWA Local Control & Dynamic Obstacle Detection**: Euclidean clustering and frame-to-frame velocity estimation across consecutive LiDAR scans, feeding into Dynamic Window Approach trajectory rollouts that avoid both static walls and predicted dynamic obstacle motion.
- **Closed-Loop Recovery Behaviors**: Monitors net displacement and cumulative yaw oscillation to trigger `ROTATE_SCAN` $\rightarrow$ `BACKTRACK` (with local transient cell clearing) $\rightarrow$ `FORCE_REPLAN` when boxed in or oscillating.
- **OpenCV Visualization & Telemetry**: Side-by-side ground truth vs. real-time occupancy map rendering with LiDAR rays, A\* path, DWA rollouts, dynamic obstacle velocity vectors, HUD metrics, PNG frame export, and MP4 video recording.

---

## Architecture

```mermaid
flowchart LR
    ENV["IndoorEnvironment\n(2D LiDAR Raycast + Dynamic Obstacles)"] -->|SensorScan| DET["DynamicObstacleDetector\n(Scan Clustering & Velocity Tracking)"]
    ENV -->|SensorScan| MAP["OccupancyGridMapper\n(Log-Odds + Distance Field)"]
    MAP -->|Occupancy Grid & Inflation| ASTAR["AStarPlanner\n(Global Path + Blockage Check)"]
    ASTAR -->|Local Target Waypoint| DWA["DynamicWindowApproach\n(Velocity/Heading Rollouts)"]
    DET -->|TrackedDynamicCluster| DWA
    MAP -->|Distance Field| DWA
    DWA -->|Candidate Velocity| REC["RecoveryManager\n(Stuck / Oscillation State Machine)"]
    REC -->|Force Replan| ASTAR
    REC -->|Command Velocity| ENV
    MAP --> VIS["OpenCVVisualizer\n(Live Window / PNG / MP4)"]
    ASTAR --> VIS
    DWA --> VIS
```

---

## Algorithms

1. **Bayesian Log-Odds Occupancy Mapping (`mapper.py`)**:
   - Each cell stores log-odds $L_t(m_i) = \text{clip}(L_{t-1}(m_i) + \Delta L, L_{\min}, L_{\max})$.
   - Cells traversed by a LiDAR ray receive $L_{\text{free}} < 0$; hit endpoints receive $L_{\text{occ}} > 0$.
   - A Euclidean distance transform (`cv2.distanceTransform`) computes exact metric clearance to the nearest occupied cell for robot footprint inflation.

2. **Global A\* Replanning (`planner.py`)**:
   - Searches an 8-connected grid using an admissible octile heuristic.
   - Applies a clearance penalty near walls and a mild multiplier on `UNKNOWN` cells so the robot prefers known free corridors while still exploring toward the goal.
   - Replans periodically and immediately whenever upcoming waypoints intersect newly mapped obstacles.

3. **Dynamic Window Approach & Moving-Obstacle Tracking (`local_planner.py`)**:
   - Clusters LiDAR hit points and matches clusters across consecutive scans to estimate `(vx, vy)` of moving obstacles.
   - Samples admissible `(v, omega)` commands within acceleration limits, predicts forward trajectories, rejects collisions against both static and linearly extrapolated dynamic obstacles, and scores heading, target proximity, clearance, and speed.

4. **Closed-Loop Recovery (`recovery.py`)**:
   - Tracks a sliding window of poses to detect stalls (minimal net translation) or yaw oscillations.
   - Executes an in-place 360° scan (`ROTATE_SCAN`), a safe reverse (`BACKTRACK`) with local transient-obstacle clearing, and a forced global replan (`FORCE_REPLAN`).

---

## Setup & Installation

```bash
git clone <your-repo-url>
cd beyond-the-map-autonomous-navigation
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

---

## Usage

### Run Preset Scenarios via CLI

```bash
# Office layout (rooms, doorways, furniture, 2 moving obstacles)
python run_navigation.py --scenario office

# Winding maze with dynamic corridor obstacle
python run_navigation.py --scenario maze

# Dynamic corridor with pillars and 3 crossing/patrolling obstacles
python run_navigation.py --scenario dynamic_corridor
```

### Live Visualization, Video Recording & JSON Metrics

```bash
# Show live OpenCV window and export MP4 video + periodic PNG keyframes
python run_navigation.py --scenario office --show --video outputs/office_nav.mp4 --frames-dir outputs/frames

# Print structured JSON metrics
python run_navigation.py --scenario dynamic_corridor --json
```

### Python API

```python
from beyond_the_map import AutonomousNavigator, SimulationConfig

config = SimulationConfig(scenario="office", max_steps=1200, seed=42)
navigator = AutonomousNavigator(config=config)
metrics = navigator.run()
print(metrics.to_dict())
```

---

## Running Tests

```bash
pytest
```

---

## Repository Structure

```text
beyond-the-map-autonomous-navigation/
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_navigation.py
├── src/
│   └── beyond_the_map/
│       ├── __init__.py
│       ├── __main__.py        # CLI entrypoint
│       ├── config.py          # Subsystem configuration dataclasses
│       ├── environment.py     # Indoor world presets & 2D LiDAR raycasting
│       ├── local_planner.py   # Dynamic obstacle detector & DWA controller
│       ├── mapper.py          # Bayesian log-odds occupancy grid mapper
│       ├── navigator.py       # Closed-loop autonomous navigation pipeline
│       ├── planner.py         # Global A* planner & blockage detection
│       ├── recovery.py        # Stuck/oscillation recovery state machine
│       ├── types.py           # Core poses, scans, metrics, and obstacle types
│       └── visualizer.py      # OpenCV side-by-side renderer & MP4/PNG export
└── tests/
    ├── test_environment.py
    ├── test_local_planner.py
    ├── test_mapper.py
    ├── test_navigation_e2e.py
    ├── test_planner.py
    └── test_recovery.py
```

---

## License

MIT License — Copyright (c) 2026 Bokka Aseen. See [LICENSE](LICENSE).
