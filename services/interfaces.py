"""Arkadaşların (US3, US5, US6) uygulayacağı soyut arayüzler.

Gerçek modüller bu sınıfları miras alıp `models.schemas` tiplerini döndürdüğü
sürece, UI'daki `build_backends()` içinde tek satır değiştirmek yeterlidir.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from models.schemas import BatchDatasetResult, MutationAndPerfResult, RLTestResult


class TestGeneratorBackend(ABC):
    """US3 – RL ile test üretimi + cover rate ölçümü."""

    __test__ = False  # pytest bu sınıfı test sanmasın

    @abstractmethod
    def generate(self, source_code: str, algorithm: str) -> RLTestResult:
        """Kod için test üretir, çalıştırır ve cover rate döndürür."""


class MutationBackend(ABC):
    """US5 – Mutation score, çalışma süresi, compilation rate."""

    @abstractmethod
    def evaluate(self, source_code: str, test_code: str) -> MutationAndPerfResult:
        """Üretilen testlerin mutasyon/performans sonuçlarını döndürür."""


class BatchBackend(ABC):
    """US6 – Veri seti bazlı toplu çalıştırma."""

    @abstractmethod
    def run(self, dataset_name: str, sample_limit: Optional[int] = None,
            algorithm: Optional[str] = None) -> BatchDatasetResult:
        """Veri setinin (alt kümesinin) ortalama sonuçlarını döndürür; algoritma verilmezse varsayılan kullanılır."""
