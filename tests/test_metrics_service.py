"""Testler: MetricsService (US2). radon yoksa atlanır."""
import pytest

pytest.importorskip("radon")

from models.schemas import METRIC_LABELS  # noqa: E402
from services.metrics_service import MetricsService  # noqa: E402

CODE = "# yorum\ndef f(a, b):\n    if a > b:\n        return a\n    return b\n"


def test_report_has_14_metrics():
    res = MetricsService().analyze(CODE)
    assert res.ok and len(res.value.to_dict()) == len(METRIC_LABELS) == 14
    assert res.value.comments == 1 and res.value.cyclomatic_complexity == 2


def test_table_is_bilingual():
    table = MetricsService.to_table(MetricsService().analyze(CODE).value)
    assert len(table) == 14 and {"Metrik", "Metric", "Değer"} <= set(table[0])


def test_compare_and_syntax_error():
    svc = MetricsService()
    assert svc.compare(CODE, CODE + "x = 1\n").ok
    bad = svc.compare(CODE, "def (:")
    assert not bad.ok and bad.error.message.startswith("Kod B")
