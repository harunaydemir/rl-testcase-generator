"""US3 – `TestGeneratorBackend` sözleşmesinin gerçek RL uygulaması."""
from __future__ import annotations

import re
import zlib
from typing import List

from core.validation import validate_source
from models.schemas import RLTestResult
from rl.agents import make_agent
from rl.env import CoverageEnv, GeneratedCase
from services.coverage_service import CoverageService
from services.interfaces import TestGeneratorBackend
from services.mutation_service import split_tests


def render_tests(cases: List[GeneratedCase]) -> str:
    """Çağrıları pytest fonksiyonlarına çevirir.

    Beklenen değer, kodun o anki çıktısıdır (regresyon testi).
    """
    blocks = []
    for number, case in enumerate(cases, 1):
        name = re.sub(r"\W", "_", case.target.name).strip("_")
        lines = [f"def test_{name}_{number}():"]
        if case.error:
            lines += ["    try:", f"        {case.call}", "    except Exception as exc:",
                      f"        assert type(exc).__name__ == {case.error!r}", "    else:",
                      f"        raise AssertionError('{case.error} bekleniyordu')"]
        elif case.result is None:
            lines.append(f"    {case.call}")
        elif case.result in ("None", "True", "False"):
            lines.append(f"    assert {case.call} is {case.result}")
        else:
            lines.append(f"    assert {case.call} == {case.result}")
        blocks.append("\n".join(lines) + "\n")
    return "\n\n".join(blocks)


class RLTestGenerator(TestGeneratorBackend):
    """Ajanı ortamda çalıştırır, testleri yazar ve pytest-cov ile ölçer."""

    def __init__(self, budget: int = 20, seed: int = 0) -> None:
        self.budget = budget
        self.seed = seed
        self.coverage = CoverageService()

    def generate(self, source_code: str, algorithm: str) -> RLTestResult:
        """Aynı kod, algoritma ve seed için aynı testi üretir; bozuk kodda boş sonuç döner."""
        if validate_source(source_code):
            return RLTestResult("", 0, 0.0, algorithm_used=algorithm)
        test_code = render_tests(self._explore(source_code, algorithm))
        report = self.coverage.measure(source_code, test_code)
        if report.failed:
            kept = [c for c in split_tests(test_code)
                    if c[4:c.index("(")] in report.passed]
            test_code = "\n\n".join(c.rstrip() + "\n" for c in kept)
            report = self.coverage.measure(source_code, test_code)
        return RLTestResult(test_code, len(report.passed), report.cover_rate,
                            report.covered_lines, report.missed_lines, algorithm)

    def _explore(self, source: str, algorithm: str) -> List[GeneratedCase]:
        seed = (zlib.crc32(source.encode("utf-8")) + self.seed) % 2 ** 31
        env = CoverageEnv([source], self.budget)
        try:
            agent = make_agent(algorithm, int(env.action_space.n), seed)
            observation, _ = env.reset(seed=seed)
            done = env.target is None
            while not done:
                action = agent.act(observation)
                observation, reward, terminated, truncated, _ = env.step(action)
                agent.learn(action, reward)
                done = terminated or truncated
            return env.cases
        finally:
            env.close()
