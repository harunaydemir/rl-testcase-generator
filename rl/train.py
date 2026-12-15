"""DQN ve PPO eğitimi.  Çalıştırma:  python -m rl.train [--steps 60000]

Yalnızca HumanEval'in çift numaralı görevleri kullanılır.
"""
from __future__ import annotations

import argparse
from typing import Any

from rl.agents import POLICY_DIR
from rl.data import humaneval_split
from rl.env import CoverageEnv

BUDGETS = (5, 10, 20)


class TrainingEnv(CoverageEnv):
    """Her bölümde farklı bütçe kullanır; politika tek bütçeye ezberlenmez."""

    def reset(self, **kwargs: Any):
        observation = super().reset(**kwargs)
        self.budget = int(self.np_random.choice(BUDGETS))
        return observation


def train(steps: int, seed: int = 0) -> None:
    """Politikaları eğitip `rl/policies/` altına kaydeder."""
    from stable_baselines3 import DQN, PPO
    env = TrainingEnv([s.code for s in humaneval_split()[0]])
    POLICY_DIR.mkdir(exist_ok=True)
    models = {
        "dqn": DQN("MlpPolicy", env, gamma=0.5, learning_rate=1e-4, batch_size=128,
                   buffer_size=steps, learning_starts=1000, exploration_fraction=0.4,
                   exploration_final_eps=0.2, tau=0.01, target_update_interval=4,
                   seed=seed, device="cpu"),
        "ppo": PPO("MlpPolicy", env, gamma=0.5, n_steps=1024, ent_coef=0.01, seed=seed, device="cpu"),
    }
    try:
        for name, model in models.items():
            model.learn(steps)
            model.save(POLICY_DIR / name, exclude=["replay_buffer"])
            print(f"{name}: {steps} adım eğitildi")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60_000)
    train(parser.parse_args().steps)
