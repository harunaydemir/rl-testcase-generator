"""Singleton konfigürasyon ve veri seti yöneticisi."""
from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

from models.schemas import CodeSample, DatasetInfo

_HUMANEVAL_SAMPLES: Tuple[CodeSample, ...] = (
    CodeSample(
        "HumanEval/0", "has_close_elements",
        '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """Herhangi iki sayı threshold'dan daha yakınsa True döndürür."""
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
''',
    ),
    CodeSample(
        "HumanEval/3", "below_zero",
        '''from typing import List


def below_zero(operations: List[int]) -> bool:
    """Bakiye herhangi bir anda sıfırın altına düşerse True döndürür."""
    balance = 0
    for op in operations:
        balance += op
        if balance < 0:
            return True
    return False
''',
    ),
    CodeSample(
        "HumanEval/31", "is_prime",
        '''def is_prime(n: int) -> bool:
    """n asal ise True döndürür."""
    if n < 2:
        return False
    k = 2
    while k * k <= n:
        if n % k == 0:
            return False
        k += 1
    return True
''',
    ),
    CodeSample(
        "HumanEval/47", "median",
        '''def median(values: list) -> float:
    """Listenin medyanını döndürür."""
    ordered = sorted(values)
    size = len(ordered)
    if size % 2 == 1:
        return ordered[size // 2]
    return (ordered[size // 2 - 1] + ordered[size // 2]) / 2
''',
    ),
    CodeSample(
        "HumanEval/55", "fib",
        '''import math


def fib(n: int) -> int:
    """n. Fibonacci sayısını döndürür."""
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)


def digits_of_fib(n: int) -> int:
    """n. Fibonacci sayısının basamak sayısı."""
    value = fib(n)
    if value == 0:
        return 1
    return int(math.log10(value)) + 1
''',
    ),
)

_DATASETS: Tuple[DatasetInfo, ...] = (
    DatasetInfo("TestGenEvalLite", "Geliştirme / ödül ayarı",
                "RL mekanizmasını ve ödül fonksiyonunu geliştirmek için."),
    DatasetInfo("TestGenEval", "Ana deneyler",
                "Coverage, mutation score ve süre ölçümü (çok büyük; alt küme önerilir)."),
    DatasetInfo("HumanEval", "Eğitim (çift no.) / değerlendirme (tek no.)",
                "Çift numaralı görevler ajan eğitiminde, tek numaralılar eğitimde görülmeden değerlendirmede kullanılır."),
    DatasetInfo("67_Python_Code_Small_DataSet", "Bağımsız dış test",
                "Farklı problem kümesinde genellenebilirlik."),
)

_ALGORITHMS: Tuple[str, ...] = ("Random", "Bandit", "DQN", "PPO")


class ConfigManager:
    """Uygulama genelinde TEK örnek (Singleton) konfigürasyon yöneticisi.

    `ConfigManager()` her çağrıldığında aynı nesne döner; örnekler iş parçacığı
    güvenli biçimde (double-checked locking) oluşturulur.
    """

    _instance: Optional["ConfigManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "ConfigManager":
        """Var olan tek örneği döndürür, yoksa oluşturur."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    inst = super().__new__(cls)
                    inst._samples = {s.task_id: s for s in _HUMANEVAL_SAMPLES}
                    cls._instance = inst
        return cls._instance

    _samples: Dict[str, CodeSample]

    @classmethod
    def get_instance(cls) -> "ConfigManager":
        """Singleton örneğine açık erişim noktası."""
        return cls()

    @classmethod
    def reset(cls) -> None:
        """Singleton'ı sıfırlar (yalnızca testler için)."""
        with cls._lock:
            cls._instance = None

    @property
    def algorithms(self) -> List[str]:
        """Desteklenen RL algoritmaları."""
        return list(_ALGORITHMS)

    @property
    def datasets(self) -> List[DatasetInfo]:
        """Desteklenen toplu test veri setleri."""
        return list(_DATASETS)

    @property
    def dataset_names(self) -> List[str]:
        """Veri seti adları."""
        return [d.name for d in _DATASETS]

    def list_samples(self) -> List[CodeSample]:
        """Tüm örnek HumanEval fonksiyonları."""
        return list(self._samples.values())

    def get_sample(self, task_id: str) -> Optional[CodeSample]:
        """task_id ile örnek döndürür; yoksa None."""
        return self._samples.get(task_id)

    def add_sample(self, sample: CodeSample) -> None:
        """Çalışma zamanında yeni örnek ekler (US6 entegrasyonu için)."""
        with self._lock:
            self._samples[sample.task_id] = sample
