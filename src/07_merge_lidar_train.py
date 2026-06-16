import os
from pathlib import Path

import gymnasium as gym
import highway_env
import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = REPO_ROOT / "logs" / "merge_lidar"
MODELS_DIR = REPO_ROOT / "models"
PLOTS_DIR = REPO_ROOT / "results" / "plots"
MODEL_PATH = MODELS_DIR / "merge_lidar_ppo.zip"
MONITOR_LOG = LOG_DIR / "monitor.csv"
TOTAL_TIMESTEPS = int(os.getenv("TOTAL_TIMESTEPS", "100000"))

LOG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value

    return func


def make_env():
    return gym.make(
        "merge-v0",
        config={
            "observation": {
                "type": "LidarObservation",
                "cells": 128,
                "maximum_range": 64,
                "normalize": True,
            },
            "policy_frequency": 2,
        },
    )


def read_monitor_data(log_dir: Path):
    candidates = sorted(log_dir.glob("*.monitor.csv")) + sorted(log_dir.glob("monitor.csv"))
    for candidate in candidates:
        try:
            return pd.read_csv(candidate, skiprows=1)
        except pd.errors.EmptyDataError:
            continue
    return None


train_env = Monitor(make_env(), str(MONITOR_LOG))

model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=linear_schedule(3e-4),
    n_steps=4096,
    batch_size=128,
    policy_kwargs=dict(net_arch=[dict(pi=[256, 256, 128], vf=[256, 256, 128])]),
    verbose=1,
    tensorboard_log=str(REPO_ROOT / "tensorboard_logs"),
    ent_coef=0.05,
    gamma=0.8,
    device="auto",
)

print(f"Starting Merge LiDAR training ({TOTAL_TIMESTEPS:,} timesteps)...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
model.save(str(MODEL_PATH))
train_env.close()
print(f"Model saved to {MODEL_PATH}")

df = read_monitor_data(LOG_DIR)
if df is not None and "r" in df.columns:
    plt.figure(figsize=(10, 5))
    plt.plot(df["r"], alpha=0.3, label="Episode Reward")
    rolling_mean = df["r"].rolling(window=50).mean()
    plt.plot(rolling_mean, label="Rolling Mean (50 episodes)", color="orange")
    plt.title("Merge-v0 LidarObservation PPO - Learning Curve (ID 5)")
    plt.xlabel("Training Episodes")
    plt.ylabel("Mean Episodic Reward (Return)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plot_path = PLOTS_DIR / "5_merge_lidar_learning_curve.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Learning curve saved to {plot_path}")
else:
    print(f"No monitor data found in {LOG_DIR}; learning curve was not generated.")

print("Training complete. Run src/08_merge_lidar_evaluate.py to generate ID 6.")
