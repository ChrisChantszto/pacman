import argparse
import os
import sys

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

# Make project root importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.ghost_sb3_env import GhostSB3Env
from ai.player_policy import RandomPlayerPolicy, PPOPlayerPolicy


def make_env(ghost: str, pacman_policy, render: bool = False):
    def _f():
        return GhostSB3Env(ghost_type=ghost, pacman_policy=pacman_policy, render_mode="human" if render else None)
    return _f


def parse_args():
    p = argparse.ArgumentParser(description="Train ghosts with PPO against a Pac-Man policy")
    p.add_argument("--ghost", type=str, choices=["blinky", "pinky", "inky", "clyde"], default="blinky")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--save-dir", type=str, default="models_ghosts")
    p.add_argument("--save-name", type=str, default="ppo_ghost")
    p.add_argument("--pacman_model", type=str, default="", help="Path to trained PPO Pac-Man model .zip; if empty, use random policy")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Pick Pac-Man policy
    pacman_policy = PPOPlayerPolicy(args.pacman_model) if args.pacman_model else RandomPlayerPolicy()

    env = DummyVecEnv([make_env(args.ghost, pacman_policy, render=args.render)])
    env = VecMonitor(env)

    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=os.path.join(args.save_dir, "tb_logs"),
        n_steps=1024,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000 // env.num_envs,
        save_path=args.save_dir,
        name_prefix=f"{args.save_name}_{args.ghost}",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    model.learn(total_timesteps=args.timesteps, callback=[checkpoint_callback])

    out_path = os.path.join(args.save_dir, f"{args.save_name}_{args.ghost}_final.zip")
    model.save(out_path)
    print(f"Saved ghost model to {out_path}")


if __name__ == "__main__":
    main()
