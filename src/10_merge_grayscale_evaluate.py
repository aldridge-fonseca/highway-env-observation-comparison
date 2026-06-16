import os
from pathlib import Path

import gymnasium as gym
import highway_env
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from stable_baselines3 import PPO


REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
PLOTS_DIR = REPO_ROOT / "results" / "plots"
MODEL_PATH = MODELS_DIR / "merge_grayscale_cnn_ppo.zip"
NUM_EPISODES = int(os.getenv("EVAL_EPISODES", "500"))

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def make_env():
    return gym.make(
        "merge-v0",
        render_mode="rgb_array",
        config={
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": (128, 64),
                "stack_size": 4,
                "weights": [0.2989, 0.5870, 0.1140],
                "scaling": 1.75,
            },
            "policy_frequency": 2,
        },
    )


model = PPO.load(str(MODEL_PATH))
eval_env = make_env()
episode_rewards = []

print(f"Starting Merge grayscale performance evaluation ({NUM_EPISODES} episodes)...")
for episode in range(NUM_EPISODES):
    obs, info = eval_env.reset()
    episode_reward = 0.0
    done = truncated = False

    while not (done or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = eval_env.step(action)
        episode_reward += reward

    episode_rewards.append(episode_reward)

    if (episode + 1) % 50 == 0 or episode + 1 == NUM_EPISODES:
        print(f"Evaluated {episode + 1}/{NUM_EPISODES} episodes")

eval_env.close()

mean_reward = float(np.mean(episode_rewards))
std_reward = float(np.std(episode_rewards))
median_reward = float(np.median(episode_rewards))

plt.figure(figsize=(10, 6))
sns.set_style("whitegrid")
parts = plt.violinplot([episode_rewards], positions=[1], showmeans=True, showmedians=True)
for body in parts["bodies"]:
    body.set_facecolor("steelblue")
    body.set_alpha(0.7)
plt.title("Merge-v0 GrayscaleObservation Performance Test - 500 Episodes (ID 8)", fontsize=14, fontweight="bold")
plt.ylabel("Episodic Reward (Return)", fontsize=12)
plt.xticks([1], ["Merge Grayscale PPO"])
plt.axhline(mean_reward, color="red", linestyle="--", linewidth=2, alpha=0.7, label="Mean")
plt.axhline(mean_reward + std_reward, color="orange", linestyle=":", linewidth=1.5, alpha=0.5)
plt.axhline(mean_reward - std_reward, color="orange", linestyle=":", linewidth=1.5, alpha=0.5)
stats_text = f"Mean: {mean_reward:.2f}\nStd Dev: {std_reward:.2f}\nMedian: {median_reward:.2f}"
plt.text(
    0.02,
    0.98,
    stats_text,
    transform=plt.gca().transAxes,
    fontsize=10,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
)
plt.legend(loc="upper right")
plt.grid(True, alpha=0.3, axis="y")
plot_path = PLOTS_DIR / "8_merge_grayscale_performance_test.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

summary_path = PLOTS_DIR / "8_merge_grayscale_performance_summary.md"
summary_path.write_text(
    "# Merge Grayscale Performance Summary\n\n"
    f"- Episodes: {NUM_EPISODES}\n"
    f"- Mean reward: {mean_reward:.4f}\n"
    f"- Standard deviation: {std_reward:.4f}\n"
    f"- Median reward: {median_reward:.4f}\n"
    f"- Minimum reward: {float(np.min(episode_rewards)):.4f}\n"
    f"- Maximum reward: {float(np.max(episode_rewards)):.4f}\n",
    encoding="utf-8",
)
np.save(PLOTS_DIR / "8_merge_grayscale_episode_rewards.npy", np.array(episode_rewards))

print(f"Violin plot saved to {plot_path}")
print(f"Summary saved to {summary_path}")
print("Performance Summary:")
print(f"  Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
print(f"  Median Reward: {median_reward:.2f}")
