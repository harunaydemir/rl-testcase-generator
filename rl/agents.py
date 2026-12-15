"""Ajanlar: rastgele baseline, UCB1 bandit ve eğitilmiş DQN/PPO politikaları."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

import numpy as np

POLICY_DIR = Path(__file__).with_name("policies")


class Agent(ABC):
    """Ortak ajan arayüzü."""

    @abstractmethod
    def act(self, observation: np.ndarray) -> int:
        """Sıradaki eylemi seçer."""

    def learn(self, action: int, reward: float) -> None:
        """Ödülle güncellenir; varsayılan olarak öğrenme yoktur."""


class RandomAgent(Agent):
    """Baseline: her adımda düzgün dağılımla rastgele strateji."""

    def __init__(self, n_actions: int, seed: int) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray) -> int:
        return int(self.rng.integers(self.n_actions))


class BanditAgent(Agent):
    """UCB1 Multi-Armed Bandit.

    Coverage kazancı zamanla tükendiği için ortalamalar üstel unutma ile tutulur.
    """

    def __init__(self, n_actions: int, seed: int, c: float = 0.5, step: float = 0.4) -> None:
        self.rng = np.random.default_rng(seed)
        self.c, self.step = c, step
        self.counts = np.zeros(n_actions)
        self.values = np.zeros(n_actions)
        self.best = 0.0

    def act(self, observation: np.ndarray) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            return int(self.rng.choice(untried))
        bonus = self.c * np.sqrt(math.log(self.counts.sum()) / self.counts)
        scores = self.values / (self.best or 1.0) + bonus
        return int(self.rng.choice(np.flatnonzero(scores == scores.max())))

    def learn(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.best = max(self.best, reward)
        rate = max(1 / self.counts[action], self.step)
        self.values[action] += rate * (reward - self.values[action])


@lru_cache(maxsize=None)
def _load_policy(name: str, folder: Path):
    from stable_baselines3 import DQN, PPO
    path = folder / f"{name.lower()}.zip"
    if not path.is_file():
        raise FileNotFoundError(f"{path} yok; önce çalıştırın: python -m rl.train")
    return {"DQN": DQN, "PPO": PPO}[name].load(path, device="cpu")


class PolicyAgent(Agent):
    """`rl.train` ile eğitilmiş Stable-Baselines3 politikası.

    PPO kendi olasılık dağılımından, DQN ise Q değerlerinin softmax'ından örnekler;
    böylece ajan sonuçsuz kalan bir eylemde takılmaz.
    """

    def __init__(self, name: str, seed: int, folder: Path = POLICY_DIR, temperature: float = 0.01) -> None:
        self.name = name
        self.model = _load_policy(name, folder)
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray) -> int:
        probabilities = self._probabilities(observation)
        return int(self.rng.choice(len(probabilities), p=probabilities / probabilities.sum()))

    def _probabilities(self, observation: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            batch = torch.as_tensor(observation[None])
            if self.name == "PPO":
                return self.model.policy.get_distribution(batch).distribution.probs[0].double().numpy()
            return torch.softmax(self.model.q_net(batch)[0].double() / self.temperature, 0).numpy()


def make_agent(name: str, n_actions: int, seed: int) -> Agent:
    """Arayüzdeki algoritma adından ajan üretir."""
    if name == "Random":
        return RandomAgent(n_actions, seed)
    if name == "Bandit":
        return BanditAgent(n_actions, seed)
    if name in ("DQN", "PPO"):
        return PolicyAgent(name, seed)
    raise ValueError(f"Bilinmeyen algoritma: {name}")
