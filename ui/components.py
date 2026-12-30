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


_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%); color: #fff;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: #e0e7ff; margin: 0 0 .9rem 0; font-size: 1rem;}
.step {display: inline-block; background: rgba(255,255,255,.16); color: #fff;
       border: 1px solid rgba(255,255,255,.3); border-radius: 999px;
       padding: .25rem .8rem; margin: .15rem .2rem .15rem 0; font-size: .85rem;}
.arrow {color: #c7d2fe; margin-right: .2rem;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
       padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,.05);}
button[data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
section[data-testid="stSidebar"] {border-right: 1px solid #e2e8f0;}
.stTextArea textarea {font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .9rem;}
</style>
"""

_STEPS = ("Kod", "Graf (US1)", "Metrikler (US2)", "RL ile test (US3)",
          "Cover rate (US4)", "Mutation (US5)", "Toplu test (US6)")


def apply_style() -> None:
    """Sayfa stilini uygular."""
    st.markdown(_CSS, unsafe_allow_html=True)


def show_header() -> None:
    """Başlık kartı ve iş akışı adımları."""
    steps = '<span class="arrow">→</span>'.join(f'<span class="step">{s}</span>' for s in _STEPS)
    st.markdown(
        '<div class="hero"><h1>🧪 Reinforcement Learning ile Otomatik Test Üretimi</h1>'
        "<p>Python kodunu analiz eder, RL ajanıyla test üretir ve testlerin kodu ne kadar "
        "kapsadığını ölçer. LLM kullanılmaz; ödül, cover rate'teki artıştır.</p>"
        f"{steps}</div>",
        unsafe_allow_html=True,
    )


def _rate_label(rate: float) -> str:
    if rate >= 90:
        return "🟢 Çok iyi"
    if rate >= 70:
        return "🟡 Orta"
    return "🔴 Düşük"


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
    st.progress(min(1.0, result.cover_rate / 100),
                text=f"{_rate_label(result.cover_rate)} · Kapsanan satır: {len(result.covered_lines)} / "
                     f"{len(result.covered_lines) + len(result.missed_lines)}")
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
