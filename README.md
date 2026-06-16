# Highway-Env Observation Comparison

This repository compares reinforcement learning agents on built-in `highway-env` driving tasks using two observation strategies: LiDAR-style range sensing and grayscale image observations.

The repository includes trained agents, source code, and result plots for Highway, Merge, and Intersection environments.

## Overview

The goal is to evaluate how observation design changes agent training and deterministic evaluation performance in highway driving simulations. Vector-style LiDAR observations provide compact geometric information, while grayscale observations require the policy to learn from stacked rendered frames.

## Environments

| Environment | Status | Notes |
|---|---|---|
| Highway | Included | DQN agents trained with LiDAR and grayscale observations. |
| Merge | Included | PPO agents trained with LiDAR and grayscale observations. |
| Intersection | Included | PPO agents trained with LiDAR and grayscale observations. |

## Observation strategies

| Observation | Policy type used | Description |
|---|---|---|
| `LidarObservation` | MLP policy | Compact vector observation built from simulated range-sensor measurements. |
| `GrayscaleObservation` | CNN policy | Stacked grayscale image observation rendered from the environment. |

## Results

| ID | Environment | Observation | Result | File |
|---|---|---|---|---|
| 1 | Highway | LiDAR | Learning curve | `results/plots/highway_lidar_learning_curve.png` |
| 2 | Highway | LiDAR | Performance test | `results/plots/highway_lidar_performance_test.png` |
| 3 | Highway | Grayscale | Learning curve | `results/plots/highway_grayscale_learning_curve.png` |
| 4 | Highway | Grayscale | Performance test | `results/plots/highway_grayscale_performance_test.png` |
| 5 | Merge | LiDAR | Learning curve | `results/plots/5_merge_lidar_learning_curve.png` |
| 6 | Merge | LiDAR | Performance test | `results/plots/6_merge_lidar_performance_test.png` |
| 7 | Merge | Grayscale | Learning curve | `results/plots/7_merge_grayscale_learning_curve.png` |
| 8 | Merge | Grayscale | Performance test | `results/plots/8_merge_grayscale_performance_test.png` |
| 9 | Intersection | LiDAR | Learning curve | `results/plots/intersection_lidar_learning_curve.png` |
| 10 | Intersection | LiDAR | Performance test | `results/plots/intersection_lidar_performance_test.png` |
| 11 | Intersection | Grayscale | Learning curve | `results/plots/intersection_grayscale_learning_curve.png` |
| 12 | Intersection | Grayscale | Performance test | `results/plots/intersection_grayscale_performance_test.png` |

### Merge evaluation summary

| Observation | Episodes | Mean reward | Std. dev. | Median reward |
|---|---:|---:|---:|---:|
| LiDAR | 500 | 25.94 | 2.91 | 27.06 |
| Grayscale | 500 | 26.85 | 3.03 | 27.73 |

### Highway with LiDAR

![Highway LiDAR learning curve](results/plots/highway_lidar_learning_curve.png)

![Highway LiDAR performance test](results/plots/highway_lidar_performance_test.png)

### Highway with grayscale observations

![Highway grayscale learning curve](results/plots/highway_grayscale_learning_curve.png)

![Highway grayscale performance test](results/plots/highway_grayscale_performance_test.png)

### Merge with LiDAR

![Merge LiDAR learning curve](results/plots/5_merge_lidar_learning_curve.png)

![Merge LiDAR performance test](results/plots/6_merge_lidar_performance_test.png)

### Merge with grayscale observations

![Merge grayscale learning curve](results/plots/7_merge_grayscale_learning_curve.png)

![Merge grayscale performance test](results/plots/8_merge_grayscale_performance_test.png)

### Intersection with LiDAR

![Intersection LiDAR learning curve](results/plots/intersection_lidar_learning_curve.png)

![Intersection LiDAR performance test](results/plots/intersection_lidar_performance_test.png)

### Intersection with grayscale observations

![Intersection grayscale learning curve](results/plots/intersection_grayscale_learning_curve.png)

![Intersection grayscale performance test](results/plots/intersection_grayscale_performance_test.png)

## Repository structure

```text
highway-env-observation-comparison/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_highway_lidar_dqn.ipynb
│   └── 02_highway_grayscale_dqn.ipynb
├── src/
│   ├── 03_intersection_lidar_train.py
│   ├── 04_intersection_lidar_evaluate.py
│   ├── 05_intersection_grayscale_train.py
│   ├── 06_intersection_grayscale_evaluate.py
│   ├── 07_merge_lidar_train.py
│   ├── 08_merge_lidar_evaluate.py
│   ├── 09_merge_grayscale_train.py
│   └── 10_merge_grayscale_evaluate.py
├── results/
│   ├── README.md
│   └── plots/
└── models/
    └── README.md
```

## Key files

- `notebooks/01_highway_lidar_dqn.ipynb`: Trains and evaluates a DQN agent on `highway-fast-v0` with `LidarObservation`.
- `notebooks/02_highway_grayscale_dqn.ipynb`: Trains and evaluates a DQN agent on `highway-fast-v0` with `GrayscaleObservation`.
- `src/03_intersection_lidar_train.py`: Trains a PPO agent on `intersection-v0` with `LidarObservation`.
- `src/04_intersection_lidar_evaluate.py`: Runs deterministic 500-episode evaluation for the LiDAR intersection agent.
- `src/05_intersection_grayscale_train.py`: Trains a CNN-based PPO agent on `intersection-v0` with grayscale observations.
- `src/06_intersection_grayscale_evaluate.py`: Runs deterministic 500-episode evaluation for the grayscale intersection agent.
- `src/07_merge_lidar_train.py`: Trains a PPO agent on built-in `merge-v0` with `LidarObservation`.
- `src/08_merge_lidar_evaluate.py`: Runs deterministic 500-episode evaluation for the LiDAR Merge agent.
- `src/09_merge_grayscale_train.py`: Trains a CNN-based PPO agent on built-in `merge-v0` with `GrayscaleObservation`.
- `src/10_merge_grayscale_evaluate.py`: Runs deterministic 500-episode evaluation for the grayscale Merge agent.
- `results/README.md`: Provides a compact index of generated plots and Merge evaluation summaries.
- `models/README.md`: Lists the included model checkpoints.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the experiments

Run the Highway experiments from the notebooks in `notebooks/`.

Run the Intersection experiments from the command line:

```bash
python src/03_intersection_lidar_train.py
python src/04_intersection_lidar_evaluate.py
python src/05_intersection_grayscale_train.py
python src/06_intersection_grayscale_evaluate.py
```

Run the Merge experiments from the command line:

```bash
python src/07_merge_lidar_train.py
python src/08_merge_lidar_evaluate.py
python src/09_merge_grayscale_train.py
python src/10_merge_grayscale_evaluate.py
```

Generated Merge plots are saved under `results/plots/`.

## Source status

All plotted results in this repository are paired with included training or evaluation code. The Merge experiments were generated from the included `merge-v0` scripts, and the resulting plots and summaries are available in `results/plots/`.
