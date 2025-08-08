import argparse
import os
import sys

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

# Ensure project root is on sys.path so 'ai' package is importable when running as a script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.pacman_player_env import PacmanPlayerEnv


def make_env(render: bool = False):
    def _f():
        return PacmanPlayerEnv(render_mode="human" if render else None)
    return _f


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--save-dir", type=str, default="models_player")
    p.add_argument("--save-name", type=str, default="ppo_pacman_player")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Wrap env for PPO
    env = DummyVecEnv([make_env(render=args.render)])
    env = VecMonitor(env)

    # Define model
    model = PPO(
        "MultiInputPolicy",  # because observation_space is Dict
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

    # Checkpoints
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000 // env.num_envs,  # save every ~50k steps
        save_path=args.save_dir,
        name_prefix=args.save_name,
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    # Train
    model.learn(total_timesteps=args.timesteps, callback=[checkpoint_callback])

    # Save final model
    out_path = os.path.join(args.save_dir, f"{args.save_name}_final.zip")
    model.save(out_path)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
