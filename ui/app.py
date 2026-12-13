"""Streamlit giriş noktası.  Çalıştırma:  streamlit run ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü

import streamlit as st  # noqa: E402

from core.config_manager import ConfigManager  # noqa: E402
from services.graph_service import GraphService  # noqa: E402
from services.interfaces import BatchBackend, MutationBackend, TestGeneratorBackend  # noqa: E402
from services.metrics_service import MetricsService  # noqa: E402
from services.batch_service import BatchRunner  # noqa: E402
from services.mock_adapter import MockTestGenerator  # noqa: E402
from services.mutation_service import MutationEvaluator  # noqa: E402
from ui import components as ui  # noqa: E402


@st.cache_resource
def build_backends() -> tuple[TestGeneratorBackend, MutationBackend, BatchBackend]:
    """Arka uçları tek yerden üretir.

    US5 (MutationEvaluator) ve US6 (BatchRunner) gerçektir. US3 hazır olunca:
        generator = RLTestGenerator()
        return generator, MutationEvaluator(), BatchRunner(generator)
    """
    return MockTestGenerator(), MutationEvaluator(), BatchRunner()


def pick_source(config: ConfigManager, label: str, key: str) -> str:
    """Örnek seçimi veya serbest kod girişi sunar ve kaynak kodu döndürür."""
    samples = config.list_samples()
    options = [s.task_id for s in samples] + ["Özel kod"]
    choice = st.selectbox(label, options, key=f"sel_{key}")
    sample = config.get_sample(choice)
    return st.text_area("Python kodu", sample.code if sample else "", height=260, key=f"code_{key}")


def main() -> None:
    """Sayfa düzenini kurar ve sekmeleri çizer."""
    st.set_page_config(page_title="RL ile Otomatik Test Üretimi", page_icon="🧪", layout="wide")
    st.title("🧪 Reinforcement Learning ile Otomatik TestCase Hazırlama")
    config = ConfigManager.get_instance()
    generator, mutation, batch = build_backends()

    with st.sidebar:
        st.header("Ayarlar")
        algorithm = st.selectbox("RL algoritması", config.algorithms, index=3)
        st.caption("Test üretimi (US3) şimdilik mock; cover rate gerçek değildir. US5 ve US6 gerçektir.")

    tab_graph, tab_metrics, tab_rl, tab_batch = st.tabs(
        ["📈 Graph (US1)", "📏 Metrikler (US2)", "🎯 Cover Rate & Test (US3-5)", "🗂️ Toplu Test (US6)"])

    with tab_graph:
        code = pick_source(config, "Örnek fonksiyon", "graph")
        mode = st.radio("Görünüm", ["İnteraktif (pyvis)", "Graphviz", "Matplotlib"], horizontal=True)
        if st.button("Graf Oluştur", type="primary"):
            res = GraphService().build_graph(code)
            ui.show_graph(res.value, mode) if res.ok else ui.show_error(res.error)

    with tab_metrics:
        service = MetricsService()
        code = pick_source(config, "Örnek fonksiyon", "metric")
        res = service.analyze(code)
        ui.show_metrics(res.value) if res.ok else ui.show_error(res.error)
        with st.expander("İki kodu karşılaştır"):
            other = pick_source(config, "Karşılaştırılacak kod (B)", "metric_b")
            cmp_res = service.compare(code, other)
            ui.show_comparison(cmp_res.value) if cmp_res.ok else ui.show_error(cmp_res.error)

    with tab_rl:
        code = pick_source(config, "Örnek fonksiyon", "rl")
        if st.button("Test Üret ve Ölç", type="primary"):
            result = generator.generate(code, algorithm)
            ui.show_coverage(result)
            st.subheader("Mutation / Performans")
            ui.show_mutation(mutation.evaluate(code, result.generated_test_code))

    with tab_batch:
        names = st.multiselect("Veri setleri", config.dataset_names, default=config.dataset_names[:1])
        limit = st.number_input("Örnek sayısı (alt küme)", 1, 5000, 50)
        if st.button("Toplu Çalıştır", type="primary") and names:
            ui.show_batch([batch.run(n, int(limit)) for n in names])


if __name__ == "__main__":
    main()
