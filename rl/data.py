"""HumanEval bölmesi: çift numaralı görevler eğitim, tek numaralılar test."""
from __future__ import annotations

from typing import List, Tuple

from models.schemas import CodeSample
from services.batch_service import BatchRunner


def humaneval_split() -> Tuple[List[CodeSample], List[CodeSample]]:
    """(eğitim, test) örnekleri; test kısmı eğitimde hiç görülmez."""
    samples = BatchRunner().load_samples("HumanEval")
    number = [int(s.task_id.split("/")[1]) for s in samples]
    return ([s for s, n in zip(samples, number) if n % 2 == 0],
            [s for s, n in zip(samples, number) if n % 2 == 1])
