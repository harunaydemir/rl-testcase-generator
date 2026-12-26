"""US3, US5, US6 için gerçekçi, deterministik sahte (mock) uygulamalar.

Aynı girdi her zaman aynı çıktıyı verir (girdi hash'inden türetilen tohum),
böylece arayüz ve testler kararlı kalır.
"""
from __future__ import annotations

import ast
import hashlib
import random
from typing import List, Optional

from models.schemas import BatchDatasetResult, MutationAndPerfResult, RLTestResult
from services.interfaces import BatchBackend, MutationBackend, TestGeneratorBackend

#: algoritma -> ortalama kapsama (%): gerçekçi sıralama Random < Bandit < DQN < PPO
_BASE_COVERAGE = {"Random": 55.0, "Bandit": 70.0, "DQN": 82.0, "PPO": 88.0}


def _rng(*parts: str) -> random.Random:
    """Girdilerden deterministik `random.Random` üretir."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:12], 16))


def _executable_lines(source: str) -> List[int]:
    """Kodun çalıştırılabilir satır numaraları (ifade başlangıçları)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return sorted({n.lineno for n in ast.walk(tree) if isinstance(n, ast.stmt)})


def _first_function(source: str) -> Optional[ast.FunctionDef]:
    """Koddaki ilk fonksiyon tanımı (yoksa None)."""
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef):
                return node
    except SyntaxError:
        pass
    return None


class MockTestGenerator(TestGeneratorBackend):
    """US3 sahte uygulaması."""

    def generate(self, source_code: str, algorithm: str) -> RLTestResult:
        """Algoritmaya göre değişen gerçekçi bir RLTestResult üretir."""
        rng = _rng(source_code, algorithm)
        lines = _executable_lines(source_code)
        rate = min(100.0, max(0.0, _BASE_COVERAGE.get(algorithm, 50.0) + rng.uniform(-6, 6)))
        n_cov = round(len(lines) * rate / 100)
        covered = sorted(rng.sample(lines, n_cov)) if lines else []
        missed = [ln for ln in lines if ln not in covered]
        cover = round(100 * len(covered) / len(lines), 2) if lines else 0.0
        func = _first_function(source_code)
        name, argc = (func.name, len(func.args.args)) if func else ("func", 0)
        test_count = rng.randint(4, 8) if algorithm in ("DQN", "PPO") else rng.randint(2, 5)
        tests = [
            f"def test_{name}_{i}():\n    {name}({', '.join(str(rng.randint(-5, 20)) for _ in range(argc))})\n"
            for i in range(1, test_count + 1)
        ]
        return RLTestResult("\n".join(tests), test_count, cover, covered, missed, algorithm)


class MockMutationEvaluator(MutationBackend):
    """US5 sahte uygulaması."""

    def evaluate(self, source_code: str, test_code: str) -> MutationAndPerfResult:
        """Test sayısına bağlı mutasyon skoru, süre ve derlenme oranı üretir."""
        rng = _rng(source_code, test_code)
        total = max(4, len(_executable_lines(source_code)) * 2)
        killed = min(total, round(total * rng.uniform(0.45, 0.9)))
        return MutationAndPerfResult(
            mutation_score=round(100 * killed / total, 2), killed_mutants=killed,
            total_mutants=total, execution_time_ms=round(rng.uniform(40, 450), 2),
            compilation_rate=round(rng.choice([100.0, 100.0, 95.0, 90.0]), 2),
        )


class MockBatchRunner(BatchBackend):
    """US6 sahte uygulaması."""

    def run(self, dataset_name: str, sample_limit: Optional[int] = None,
            algorithm: Optional[str] = None) -> BatchDatasetResult:
        """Veri seti adına göre sabit, makul ortalamalar döndürür."""
        rng = _rng(dataset_name, str(sample_limit))
        return BatchDatasetResult(
            dataset_name=dataset_name, sample_count=sample_limit or 100,
            avg_coverage=round(rng.uniform(65, 90), 2),
            avg_mutation_score=round(rng.uniform(45, 80), 2),
            avg_execution_time_ms=round(rng.uniform(80, 400), 2),
            avg_compilation_rate=round(rng.uniform(92, 100), 2),
        )
