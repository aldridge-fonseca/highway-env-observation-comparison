# Results

This folder stores generated plots and small evaluation summaries for the built-in `highway-env` observation comparison experiments.

## Plot index

| ID | Environment | Observation | Result | File |
|---|---|---|---|---|
| 1 | Highway | LiDAR | Learning curve | `plots/highway_lidar_learning_curve.png` |
| 2 | Highway | LiDAR | Performance test | `plots/highway_lidar_performance_test.png` |
| 3 | Highway | Grayscale | Learning curve | `plots/highway_grayscale_learning_curve.png` |
| 4 | Highway | Grayscale | Performance test | `plots/highway_grayscale_performance_test.png` |
| 5 | Merge | LiDAR | Learning curve | `plots/5_merge_lidar_learning_curve.png` |
| 6 | Merge | LiDAR | Performance test | `plots/6_merge_lidar_performance_test.png` |
| 7 | Merge | Grayscale | Learning curve | `plots/7_merge_grayscale_learning_curve.png` |
| 8 | Merge | Grayscale | Performance test | `plots/8_merge_grayscale_performance_test.png` |
| 9 | Intersection | LiDAR | Learning curve | `plots/intersection_lidar_learning_curve.png` |
| 10 | Intersection | LiDAR | Performance test | `plots/intersection_lidar_performance_test.png` |
| 11 | Intersection | Grayscale | Learning curve | `plots/intersection_grayscale_learning_curve.png` |
| 12 | Intersection | Grayscale | Performance test | `plots/intersection_grayscale_performance_test.png` |

## Merge summaries

The recreated Merge runs also include 500-episode deterministic evaluation summaries:

- `plots/6_merge_lidar_performance_summary.md`
- `plots/8_merge_grayscale_performance_summary.md`

The corresponding episode reward arrays are included as `.npy` files for reproducibility of the performance plots.
