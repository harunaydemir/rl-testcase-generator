"""US6 – Birden fazla kodu sırayla çalıştırıp toplu sonuç üretir.

Örnekler `data/<veri_seti>.jsonl` dosyasından okunur (her satır:
{"task_id": ..., "entry_point": ..., "code": ...} veya HumanEval biçimi
"prompt" + "canonical_solution"). HumanEval için dosya yoksa projedeki
yerleşik örnekler kullanılır. Verisi olmayan veri setinde sample_count 0 döner.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import List, Optional

from core.config_manager import ConfigManager
from models.schemas import BatchDatasetResult, CodeSample
from services.interfaces import BatchBackend, MutationBackend, TestGeneratorBackend
from services.mock_adapter import MockTestGenerator
from services.mutation_service import MutationEvaluator

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class BatchRunner(BatchBackend):
    """US6 gerçek uygulaması.

    `generator` verilmezse US3 hazır olana kadar mock üretici kullanılır;
    bu durumda test kodu ve coverage değerleri gerçek değildir.
    """

    def __init__(self, generator: Optional[TestGeneratorBackend] = None,
                 evaluator: Optional[MutationBackend] = None,
                 algorithm: str = "PPO", data_dir: Path = _DATA_DIR) -> None:
        self.generator = generator or MockTestGenerator()
        self.evaluator = evaluator or MutationEvaluator()
        self.algorithm = algorithm
        self.data_dir = Path(data_dir)

    def load_samples(self, dataset_name: str) -> List[CodeSample]:
        """Veri setinin örneklerini döndürür; veri yoksa boş liste."""
        path = self.data_dir / f"{dataset_name}.jsonl"
        if not path.is_file():
            return ConfigManager().list_samples() if dataset_name == "HumanEval" else []
        samples = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                code = row.get("code") or row["prompt"] + row["canonical_solution"]
                samples.append(CodeSample(row["task_id"], row["entry_point"], code))
        return samples

    def run(self, dataset_name: str, sample_limit: Optional[int] = None,
            algorithm: Optional[str] = None) -> BatchDatasetResult:
        """Örnekleri sırayla çalıştırır ve ortalamaları döndürür (algoritma verilmezse self.algorithm).

        Hata veren örnek toplu çalışmayı durdurmaz; ortalamalara 0 olarak girer.
        """
        samples = self.load_samples(dataset_name)[:sample_limit]
        rows = []
        for sample in samples:
            try:
                test = self.generator.generate(sample.code, algorithm or self.algorithm)
                result = self.evaluator.evaluate(sample.code, test.generated_test_code)
                rows.append((test.cover_rate, result.mutation_score,
                             result.execution_time_ms, result.compilation_rate))
            except Exception:  # noqa: BLE001 - tek örnek tüm raporu bozmasın
                rows.append((0.0, 0.0, 0.0, 0.0))
        averages = [round(mean(col), 2) for col in zip(*rows)] if rows else [0.0] * 4
        return BatchDatasetResult(dataset_name, len(rows), *averages)
