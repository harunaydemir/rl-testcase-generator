"""Gymnasium ortamı: eylem = girdi stratejisi, ödül = cover rate artışı."""
from __future__ import annotations

import ast
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import gymnasium as gym
import numpy as np

from rl.inputs import KINDS, STRATEGIES, InputGenerator, Target, find_constants, find_targets
from rl.sandbox import Sandbox
from services.coverage_service import executable_lines


@dataclass(frozen=True)
class GeneratedCase:
    """Ajanın ürettiği ve çalıştırılmış tek bir çağrı."""

    target: Target
    call: str
    result: Optional[str]
    error: Optional[str]
    gain: float


def _line_map(source: str) -> Dict[int, int]:
    """Çok satırlı ifadelerde her satırı ifadenin ilk satırına eşler."""
    mapping: Dict[int, int] = {}
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.stmt, ast.ExceptHandler))]
    for node in sorted(nodes, key=lambda n: (n.lineno, -(n.end_lineno or n.lineno))):
        body = getattr(node, "body", None)
        end = body[0].lineno - 1 if body else node.end_lineno
        for line in range(node.lineno, max(node.lineno, end or node.lineno) + 1):
            mapping[line] = node.lineno
    return mapping


class _Program:
    """Bir kaynak kodun bölümler arasında değişmeyen bilgileri."""

    def __init__(self, source: str) -> None:
        self.box = Sandbox(source)
        self.statements: Set[int] = set(executable_lines(source))
        self.lines = _line_map(source)
        self.imported = self.to_statements(self.box.loaded["lines"])
        self.constants = find_constants(source)
        self.targets = find_targets(source) if self.box.loaded["status"] == "ok" else []
        owners = {t.owner for t in self.targets if t.owner}
        usable = {o for o in owners if self.box.call(f"{o}()")["status"] == "ok"}
        self.targets = [t for t in self.targets if t.owner is None or t.owner in usable]

    def to_statements(self, lines: Sequence[int]) -> Set[int]:
        """Geçilen ham satırları coverage.py ifadelerine çevirir."""
        return {self.lines.get(n, n) for n in lines} & self.statements


class CoverageEnv(gym.Env):
    """Her adımda bir çağrı üretip çalıştırır.

    Eylem: `STRATEGIES` içinden bir girdi stratejisi.
    Ödül: o adımda cover rate'teki artış (0-1 arası oran).
    Bölüm, erişilebilir satırlar bitince veya bütçe dolunca sona erer.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(self, sources: Sequence[str], budget: int = 20) -> None:
        super().__init__()
        if not sources:
            raise ValueError("En az bir kaynak kod gerekli")
        self.sources = list(sources)
        self.budget = budget
        size = 4 + 2 * len(STRATEGIES) + len(KINDS)
        self.action_space = gym.spaces.Discrete(len(STRATEGIES))
        self.observation_space = gym.spaces.Box(0.0, 1.0, (size,), np.float32)
        self._programs: Dict[int, _Program] = {}
        self.cases: List[GeneratedCase] = []

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Yeni bölüm başlatır; `options={"index": i}` belirli bir kodu seçer."""
        super().reset(seed=seed)
        index = (options or {}).get("index")
        index = int(self.np_random.integers(len(self.sources))) if index is None else index
        if index not in self._programs:
            self._programs[index] = _Program(self.sources[index])
        self.program = self._programs[index]
        self.inputs = InputGenerator(self.program.constants,
                                     random.Random(int(self.np_random.integers(2 ** 31))))
        self.covered: Set[int] = set(self.program.imported)
        self.cases = []
        self._calls: Set[str] = set()
        self._seeds: Dict[str, List[List[Any]]] = {}
        self._stale: Dict[str, int] = {}
        self._pulls = np.zeros(len(STRATEGIES))
        self._wins = np.zeros(len(STRATEGIES))
        self.steps, self._since_gain = 0, 0
        self.target = self._next_target()
        return self._observe(), {"cover_rate": self.cover_rate}

    @property
    def cover_rate(self) -> float:
        """Anlık satır coverage'ı (0-100)."""
        total = len(self.program.statements)
        return 100 * len(self.covered) / total if total else 0.0

    def _next_target(self) -> Optional[Target]:
        """Eksik satırı en çok, sonuçsuz denemesi en az olan fonksiyonu seçer."""
        missing = self.program.statements - self.covered
        scored = [(len(t.lines & missing) / (1 + self._stale.get(t.expr, 0)), -i, t)
                  for i, t in enumerate(self.program.targets) if t.lines & missing]
        return max(scored, key=lambda s: s[:2])[2] if scored else None

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Stratejiyle bir çağrı üretir, çalıştırır ve coverage artışını ödül verir."""
        if self.target is None:
            return self._observe(), 0.0, True, False, {"cover_rate": self.cover_rate}
        target, before = self.target, self.cover_rate
        args = self.inputs.arguments(target, STRATEGIES[int(action)], self._seeds.get(target.expr, []))
        text = target.call(args)
        gain = 0.0
        if text not in self._calls:
            self._calls.add(text)
            reply = self.program.box.call(text)
            if reply["status"] != "discard":
                self.covered |= self.program.to_statements(reply["lines"])
                gain = (self.cover_rate - before) / 100
                if gain > 0 or reply["status"] == "ok":
                    self.cases.append(GeneratedCase(target, text, reply["result"], reply["error"], gain))
        self.steps += 1
        self._pulls[action] += 1
        self._wins[action] += gain > 0
        self._since_gain = 0 if gain > 0 else self._since_gain + 1
        self._stale[target.expr] = 0 if gain > 0 else self._stale.get(target.expr, 0) + 1
        if gain > 0:
            self._seeds.setdefault(target.expr, []).append(args)
        self.target = self._next_target()
        done = self.target is None
        return self._observe(), gain, done, self.steps >= self.budget and not done, {
            "cover_rate": self.cover_rate}

    def _observe(self) -> np.ndarray:
        kinds = {spec[0] for spec in self.target.params} if self.target else set()
        stale = self._stale.get(self.target.expr, 0) if self.target else 0
        return np.clip(np.concatenate([
            [self.cover_rate / 100, 1 - self.steps / self.budget,
             self._since_gain / self.budget, stale / self.budget],
            self._pulls / 5, self._wins / np.maximum(self._pulls, 1),
            [float(k in kinds) for k in KINDS],
        ]), 0.0, 1.0).astype(np.float32)

    def close(self) -> None:
        """Açık alt süreçleri kapatır."""
        for program in self._programs.values():
            program.box.close()
        self._programs.clear()
