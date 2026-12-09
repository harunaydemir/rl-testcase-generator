"""Ekip genelinde paylaşılan ortak veri sözleşmesi (Data Contract).

US3 (RL), US5 (Mutation/Perf) ve US6 (Toplu test) modülleri bu sınıfları
döndürdüğü sürece arayüz kodunda hiçbir değişiklik gerekmez.

Yüzde değerleri (cover_rate, mutation_score, compilation_rate ...) 0-100
aralığındadır.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")


def _check_percent(name: str, value: float) -> None:
    """Değerin 0-100 aralığında olduğunu doğrular."""
    if not 0.0 <= float(value) <= 100.0:
        raise ValueError(f"{name} 0-100 aralığında olmalı, gelen: {value}")


def _check_non_negative(name: str, value: float) -> None:
    """Değerin negatif olmadığını doğrular."""
    if float(value) < 0:
        raise ValueError(f"{name} negatif olamaz, gelen: {value}")


class _DictMixin:
    """Tüm sözleşme sınıflarına ortak `to_dict` davranışı verir."""

    def to_dict(self) -> Dict[str, Any]:
        """Dataclass'ı düz sözlüğe çevirir."""
        return asdict(self)  # type: ignore[call-overload]


# --------------------------------------------------------------------------- #
# Servis sonuç zarfı (hata nesnesi) – çökmek yerine bunu döndürürüz
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AnalysisError(_DictMixin):
    """Servislerin çökmek yerine döndürdüğü anlamlı hata nesnesi."""

    kind: str  # "syntax" | "empty" | "unexpected" | "dependency"
    message: str
    lineno: Optional[int] = None
    offset: Optional[int] = None


@dataclass
class ServiceResult(Generic[T]):
    """Başarılı değer VEYA hata taşıyan genel sonuç zarfı."""

    value: Optional[T] = None
    error: Optional[AnalysisError] = None

    @property
    def ok(self) -> bool:
        """Hata yoksa ve değer varsa True."""
        return self.error is None and self.value is not None


# --------------------------------------------------------------------------- #
# US2 – Metrikler
# --------------------------------------------------------------------------- #
#: alan adı -> (Türkçe etiket, İngilizce etiket); tek doğruluk kaynağı.
METRIC_LABELS: Dict[str, Tuple[str, str]] = {
    "loc": ("LOC (Toplam Satır)", "Lines of Code"),
    "lloc": ("LLOC (Mantıksal Satır)", "Logical Lines of Code"),
    "sloc": ("SLOC (Kaynak Satır)", "Source Lines of Code"),
    "comments": ("Yorumlar", "Comments"),
    "multi": ("Çoklu (Çok Satırlı Dize)", "Multi-line Strings"),
    "blank": ("Boş Satırlar", "Blank Lines"),
    "halstead_difficulty": ("Halstead Zorluk", "Halstead Difficulty"),
    "halstead_effort": ("Halstead Çaba", "Halstead Effort"),
    "halstead_length": ("Halstead Uzunluk", "Halstead Length"),
    "halstead_time": ("Halstead Zaman (sn)", "Halstead Time (s)"),
    "halstead_vocabulary": ("Halstead Kelime Haznesi", "Halstead Vocabulary"),
    "halstead_volume": ("Halstead Hacim", "Halstead Volume"),
    "cyclomatic_complexity": ("Çevrimsel Karmaşıklık", "Cyclomatic Complexity"),
    "maintainability_index": ("Sürdürülebilirlik İndeksi", "Maintainability Index"),
}


@dataclass
class MetricReport(_DictMixin):
    """Bir kod parçasına ait 14 metrik."""

    loc: float = 0
    lloc: float = 0
    sloc: float = 0
    comments: float = 0
    multi: float = 0
    blank: float = 0
    halstead_difficulty: float = 0.0
    halstead_effort: float = 0.0
    halstead_length: float = 0.0
    halstead_time: float = 0.0
    halstead_vocabulary: float = 0.0
    halstead_volume: float = 0.0
    cyclomatic_complexity: float = 0.0
    maintainability_index: float = 0.0


# --------------------------------------------------------------------------- #
# US3 / US5 / US6 – Arkadaşların modül çıktıları
# --------------------------------------------------------------------------- #
@dataclass
class RLTestResult(_DictMixin):
    """US3: RL ajanının ürettiği test ve ölçülen kapsama."""

    generated_test_code: str
    test_count: int
    cover_rate: float
    covered_lines: List[int] = field(default_factory=list)
    missed_lines: List[int] = field(default_factory=list)
    algorithm_used: str = "Random"  # Random / Bandit / DQN / PPO

    def __post_init__(self) -> None:
        _check_percent("cover_rate", self.cover_rate)
        _check_non_negative("test_count", self.test_count)


@dataclass
class MutationAndPerfResult(_DictMixin):
    """US5: Mutasyon skoru, çalışma süresi ve derlenme oranı."""

    mutation_score: float
    killed_mutants: int
    total_mutants: int
    execution_time_ms: float
    compilation_rate: float

    def __post_init__(self) -> None:
        _check_percent("mutation_score", self.mutation_score)
        _check_percent("compilation_rate", self.compilation_rate)
        _check_non_negative("execution_time_ms", self.execution_time_ms)
        if self.killed_mutants > self.total_mutants:
            raise ValueError("killed_mutants, total_mutants değerinden büyük olamaz")


@dataclass
class BatchDatasetResult(_DictMixin):
    """US6: Veri seti bazlı toplu test raporu."""

    dataset_name: str
    sample_count: int
    avg_coverage: float
    avg_mutation_score: float
    avg_execution_time_ms: float
    avg_compilation_rate: float

    def __post_init__(self) -> None:
        for name in ("avg_coverage", "avg_mutation_score", "avg_compilation_rate"):
            _check_percent(name, getattr(self, name))
        _check_non_negative("sample_count", self.sample_count)


# --------------------------------------------------------------------------- #
# Yardımcı veri tipleri
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CodeSample(_DictMixin):
    """Bir HumanEval benzeri örnek fonksiyon."""

    task_id: str
    entry_point: str
    code: str


@dataclass(frozen=True)
class DatasetInfo(_DictMixin):
    """Desteklenen veri setinin açıklaması ve proje belgesindeki rolü."""

    name: str
    role: str
    description: str


@dataclass(frozen=True)
class ComparisonRow(_DictMixin):
    """İki kodun metrik karşılaştırmasında bir satır."""

    field: str
    label_tr: str
    label_en: str
    value_a: float
    value_b: float
    delta: float
