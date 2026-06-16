# Models

This folder contains selected trained model checkpoints that are small enough to keep with the public project.

## Included checkpoints

- `highway_lidar_dqn.zip`: DQN checkpoint trained on `highway-fast-v0` with `LidarObservation`.
- `highway_grayscale_dqn.zip`: DQN checkpoint trained on `highway-fast-v0` with `GrayscaleObservation`.
- `merge_lidar_ppo.zip`: PPO checkpoint trained on built-in `merge-v0` with `LidarObservation`.
- `merge_grayscale_cnn_ppo.zip`: CNN-based PPO checkpoint trained on built-in `merge-v0` with `GrayscaleObservation`.

## Not included

Intermediate checkpoints, TensorBoard event files, monitor CSV logs, and larger generated training artifacts are intentionally excluded from the public staging folder.
