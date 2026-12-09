"""US2 – `radon` ile 14 kod metriği üretimi ve karşılaştırma."""
from __future__ import annotations

from typing import Any, Dict, List

from core.validation import safe_run
from models.schemas import (METRIC_LABELS, AnalysisError, ComparisonRow,
                            MetricReport, ServiceResult)


class MetricsService:
    """Python kodundan LOC/Halstead/CC/MI metriklerini hesaplar."""

    def analyze(self, source: str) -> ServiceResult[MetricReport]:
        """Kod için `MetricReport` üretir; hata durumunda hata nesnesi döner."""
        return safe_run(source, self._compute)

    @staticmethod
    def _compute(source: str) -> MetricReport:
        # radon geç import edilir: eksikse servis çökmez, 'dependency' hatası döner.
        from radon.complexity import cc_visit
        from radon.metrics import h_visit, mi_visit
        from radon.raw import analyze

        raw = analyze(source)
        halstead = h_visit(source).total
        blocks = cc_visit(source)
        # Modül CC'si: üst düzey blokların (fonksiyon/sınıf) toplamı; blok yoksa 1.
        cc_total = sum(b.complexity for b in blocks) if blocks else 1
        values: Dict[str, float] = {
            "loc": raw.loc, "lloc": raw.lloc, "sloc": raw.sloc,
            "comments": raw.comments, "multi": raw.multi, "blank": raw.blank,
            "halstead_difficulty": halstead.difficulty,
            "halstead_effort": halstead.effort,
            "halstead_length": halstead.length,
            "halstead_time": halstead.time,
            "halstead_vocabulary": halstead.vocabulary,
            "halstead_volume": halstead.volume,
            "cyclomatic_complexity": cc_total,
            "maintainability_index": mi_visit(source, multi=True),
        }
        return MetricReport(**{k: round(float(v), 2) for k, v in values.items()})

    @staticmethod
    def to_dict(report: MetricReport) -> Dict[str, Dict[str, Any]]:
        """{alan: {tr, en, value}} sözlüğü (iki dilli etiketlerle)."""
        data = report.to_dict()
        return {f: {"tr": tr, "en": en, "value": data[f]}
                for f, (tr, en) in METRIC_LABELS.items()}

    @staticmethod
    def to_table(report: MetricReport) -> List[Dict[str, Any]]:
        """Tablo (satır listesi) formatı – `pd.DataFrame(...)` ile doğrudan gösterilir."""
        return [{"Metrik": v["tr"], "Metric": v["en"], "Değer": v["value"]}
                for v in MetricsService.to_dict(report).values()]

    def compare(self, source_a: str, source_b: str) -> ServiceResult[List[ComparisonRow]]:
        """İki kodu yan yana karşılaştırır (delta = B - A)."""
        res_a, res_b = self.analyze(source_a), self.analyze(source_b)
        for side, res in (("A", res_a), ("B", res_b)):
            if not res.ok:
                err = res.error
                return ServiceResult(error=AnalysisError(
                    err.kind, f"Kod {side}: {err.message}", err.lineno, err.offset))
        a, b = res_a.value.to_dict(), res_b.value.to_dict()
        rows = [ComparisonRow(f, tr, en, a[f], b[f], round(b[f] - a[f], 2))
                for f, (tr, en) in METRIC_LABELS.items()]
        return ServiceResult(value=rows)

    @staticmethod
    def comparison_table(rows: List[ComparisonRow]) -> List[Dict[str, Any]]:
        """Karşılaştırma satırlarını tablo formatına çevirir."""
        return [{"Metrik": r.label_tr, "Metric": r.label_en,
                 "Kod A": r.value_a, "Kod B": r.value_b, "Fark (B-A)": r.delta}
                for r in rows]
