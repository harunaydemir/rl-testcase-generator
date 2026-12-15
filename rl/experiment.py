"""Ajanları karşılaştırır ve rapor tablosunu yazar.  Çalıştırma:  python -m rl.experiment

Çıktılar: docs/rl_sonuclar.csv ve docs/rl_sonuclar.md
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from core.config_manager import ConfigManager
from models.schemas import CodeSample
from rl.agents import make_agent
from rl.data import humaneval_split
from rl.env import CoverageEnv
from services.batch_service import BatchRunner
from services.mutation_service import MutationEvaluator
from services.rl_service import RLTestGenerator

DOCS = Path(__file__).resolve().parents[1] / "docs"
BUDGETS = (5, 10, 20)


def datasets() -> Dict[str, List[CodeSample]]:
    """Deneyde kullanılan, eğitimde görülmemiş örnekler."""
    runner = BatchRunner()
    return {"HumanEval (test yarısı)": humaneval_split()[1],
            "TestGenEval (alt küme)": runner.load_samples("TestGenEval"),
            "TestGenEvalLite (alt küme)": runner.load_samples("TestGenEvalLite")}


def episode(env: CoverageEnv, name: str, index: int, seed: int) -> float:
    """Tek bölüm oynatır ve ulaşılan cover rate'i döndürür."""
    observation, _ = env.reset(seed=seed, options={"index": index})
    agent = make_agent(name, int(env.action_space.n), seed)
    done = env.target is None
    while not done:
        action = agent.act(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        agent.learn(action, reward)
        done = terminated or truncated
    return env.cover_rate


def coverage_rows(dataset: str, samples: List[CodeSample], seeds: int) -> List[dict]:
    """Her bütçe ve algoritma için ortalama cover rate satırları."""
    rows = []
    env = CoverageEnv([s.code for s in samples])
    try:
        for budget in BUDGETS:
            env.budget = budget
            baseline = None
            for name in ConfigManager().algorithms:
                rates = np.array([[episode(env, name, i, 1000 * seed + i) for i in range(len(samples))]
                                  for seed in range(seeds)])
                baseline = rates if baseline is None else baseline
                gap = (rates - baseline).mean(axis=0)
                start = np.mean([len(p.imported) / len(p.statements) for p in env._programs.values()])
                rows.append({
                    "Veri seti": dataset, "Örnek": len(samples), "Bütçe (çağrı)": budget,
                    "Algoritma": name, "Testsiz (import) %": round(100 * start, 2),
                    "Cover rate %": round(rates.mean(), 2),
                    "Std (seed)": round(rates.mean(axis=1).std(ddof=1), 2) if seeds > 1 else 0.0,
                    "Random'a fark": round(gap.mean(), 2),
                    "Fark %95 GA ±": round(1.96 * gap.std(ddof=1) / np.sqrt(len(samples)), 2)})
                print(rows[-1], flush=True)
    finally:
        env.close()
    return rows


def mutation_rows(dataset: str, samples: List[CodeSample]) -> List[dict]:
    """Uçtan uca (pytest-cov + US5) ölçüm: 20 çağrılık bütçe, tek seed."""
    rows, evaluator = [], MutationEvaluator()
    for name in ConfigManager().algorithms:
        tests = [RLTestGenerator().generate(s.code, name) for s in samples]
        scores = [evaluator.evaluate(s.code, t.generated_test_code) for s, t in zip(samples, tests)]
        rows.append({"Veri seti": dataset, "Algoritma": name,
                     "Cover rate % (pytest-cov)": round(np.mean([t.cover_rate for t in tests]), 2),
                     "Mutation score %": round(np.mean([m.mutation_score for m in scores]), 2),
                     "Ort. test sayısı": round(np.mean([t.test_count for t in tests]), 1)})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    """Deneyi çalıştırır ve tabloları kaydeder."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    seeds = parser.parse_args().seeds
    data = datasets()
    cover = pd.DataFrame([r for name, s in data.items() for r in coverage_rows(name, s, seeds)])
    mutation = pd.DataFrame(mutation_rows("HumanEval (test yarısı)", data["HumanEval (test yarısı)"]))
    DOCS.mkdir(exist_ok=True)
    cover.to_csv(DOCS / "rl_sonuclar.csv", index=False, encoding="utf-8-sig")
    text = f"# US3 sonuçları\n\n## Cover rate ({seeds} seed ortalaması)\n\n{to_markdown(cover)}\n\n" \
           f"## Mutation score (bütçe 20, tek seed)\n\n{to_markdown(mutation)}\n"
    (DOCS / "rl_sonuclar.md").write_text(text, encoding="utf-8")


def to_markdown(frame: pd.DataFrame) -> str:
    """DataFrame'i markdown tablosuna çevirir."""
    rows = [list(frame.columns), ["---"] * len(frame.columns), *frame.values.tolist()]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


if __name__ == "__main__":
    main()
