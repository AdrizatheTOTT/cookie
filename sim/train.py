"""Train the tracking policy with PPO.

    python train.py --out runs/my_policy     # 3 M steps, saves runs/my_policy.zip
    python train.py --steps 500000      # quick check
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from nosebot.env import NoseBotEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/policy")
    args = p.parse_args()

    env = make_vec_env(NoseBotEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, device="cpu",
                n_steps=1024, batch_size=512, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[64, 64]))      # small enough for an ESP32
    model.learn(total_timesteps=args.steps, progress_bar=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print("saved", args.out + ".zip")
