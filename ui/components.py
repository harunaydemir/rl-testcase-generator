"""Streamlit görsel bileşenleri (yalnızca sunum; iş mantığı services/ içindedir)."""
from __future__ import annotations

from typing import List

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from models.schemas import (AnalysisError, BatchDatasetResult, ComparisonRow,
                            MetricReport, MutationAndPerfResult, RLTestResult)
from services.graph_service import GraphService
from services.metrics_service import MetricsService


def show_error(error: AnalysisError) -> None:
    """Servis hatasını kullanıcı dostu biçimde gösterir."""
    where = f" (satır {error.lineno})" if error.lineno else ""
    st.error(f"{error.message}{where}")


def show_graph(graph, mode: str) -> None:
    """Grafı seçilen biçimde (pyvis / graphviz / matplotlib) çizer."""
    counts = GraphService.summary(graph)
    st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
    if mode == "İnteraktif (pyvis)":
        res = GraphService.to_pyvis_html(graph)
        if res.ok:
            components.html(res.value, height=620, scrolling=True)
        else:
            show_error(res.error)
    elif mode == "Graphviz":
        st.graphviz_chart(GraphService.to_dot(graph), width="stretch")
    else:
        st.pyplot(GraphService.to_matplotlib(graph))


def show_metrics(report: MetricReport) -> None:
    """14 metriği iki dilli tablo olarak gösterir."""
    st.dataframe(pd.DataFrame(MetricsService.to_table(report)),
                 hide_index=True, width="stretch")


def show_comparison(rows: List[ComparisonRow]) -> None:
    """İki kodun metrik karşılaştırma tablosu."""
    st.dataframe(pd.DataFrame(MetricsService.comparison_table(rows)),
                 hide_index=True, width="stretch")


def show_coverage(result: RLTestResult) -> None:
    """US4: Cover rate ve test sayısı gösterimi (satır bazlı kapsama dahil)."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Cover Rate", f"%{result.cover_rate:.2f}")
    c2.metric("Test Sayısı", result.test_count)
    c3.metric("Algoritma", result.algorithm_used)
    st.progress(min(1.0, result.cover_rate / 100))
    st.caption(f"✅ Kapsanan satırlar: {result.covered_lines or '-'}")
    st.caption(f"❌ Kaçırılan satırlar: {result.missed_lines or '-'}")
    with st.expander("Üretilen test kodu"):
        st.code(result.generated_test_code, language="python")


def show_mutation(result: MutationAndPerfResult) -> None:
    """US5 çıktısını metrik kartları olarak gösterir."""
    cols = st.columns(4)
    cols[0].metric("Mutation Score", f"%{result.mutation_score:.2f}",
                   f"{result.killed_mutants}/{result.total_mutants} öldürüldü")
    cols[1].metric("Çalışma Süresi", f"{result.execution_time_ms:.1f} ms")
    cols[2].metric("Compilation Rate", f"%{result.compilation_rate:.1f}")
    cols[3].metric("Toplam Mutant", result.total_mutants)


def show_batch(results: List[BatchDatasetResult]) -> None:
    """US6 veri seti bazlı rapor tablosu."""
    table = pd.DataFrame([r.to_dict() for r in results])
    st.dataframe(table, hide_index=True, width="stretch")
    empty = [r.dataset_name for r in results if r.sample_count == 0]
    if empty:
        st.warning("Şu veri setleri için örnek bulunamadı (data/<ad>.jsonl yok): " + ", ".join(empty))
    st.download_button("Raporu CSV olarak indir", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="toplu_test_raporu.csv", mime="text/csv", on_click="ignore")
