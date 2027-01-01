# Robot Manipulation & Navigation

Three robotics projects in Python, run in simulation with [robosuite](https://robosuite.ai/) and MuJoCo.

| Folder | What it does |
| --- | --- |
| [`pid-control/`](pid-control) | PID controllers and scripted policies that stack blocks, assemble a nut onto a peg and open a door with a simulated robot arm |
| [`camera-calibration/`](camera-calibration) | Hand-eye calibration: finds a red cube in camera images, solves for the camera-to-robot transform and merges multi-camera depth into one point cloud |
| [`slam-motion-planning/`](slam-motion-planning) | Experiments on EKF-SLAM and on PRM and RRT motion planning: noise and parameter studies, plus an improved planner measured against the baseline (plots and CSVs in `results/`) |

## Planner results

The improved planners post-process paths: PRM shortcuts waypoints whose straight-line connection is collision-free, and RRT adds adaptive goal bias plus path smoothing. On the narrow-corridor map, over 20 trials each, every run still reached the goal and paths got shorter, at the cost of more planning time:

| Planner | Avg path length | Path std dev | Avg planning time |
| --- | ---: | ---: | ---: |
| PRM baseline | 20.1 | 4.2 | 0.51 s |
| PRM improved | **18.8** | 2.7 | 0.69 s |
| RRT baseline | 21.7 | 3.1 | 0.09 s |
| RRT improved | **18.1** | 1.4 | 0.30 s |

| RRT baseline | RRT improved |
| --- | --- |
| ![RRT baseline path](slam-motion-planning/results/partBC_full/C_before_after_rrt_baseline.png) | ![RRT improved path](slam-motion-planning/results/partBC_full/C_before_after_rrt_improved.png) |

## Setup

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-3.13.txt
```

Each folder has its own `test.py` or `test_*.py` entry point.
