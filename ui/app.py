"""Streamlit giriş noktası.  Çalıştırma:  streamlit run ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü

import streamlit as st  # noqa: E402

from core.config_manager import ConfigManager  # noqa: E402
from core.validation import validate_source  # noqa: E402
from services.coverage_service import run_user_tests  # noqa: E402
from services.graph_service import GraphService  # noqa: E402
from services.interfaces import BatchBackend, MutationBackend, TestGeneratorBackend  # noqa: E402
from services.metrics_service import MetricsService  # noqa: E402
from services.batch_service import BatchRunner  # noqa: E402
from services.mutation_service import MutationEvaluator  # noqa: E402
from services.rl_service import RLTestGenerator  # noqa: E402
from ui import components as ui  # noqa: E402


ALGORITHM_TYPES = {
    "Random": "Baseline",
    "Bandit": "Bandit (UCB1)",
    "DQN": "Değer tabanlı",
    "PPO": "Aktör-Kritik",
}

ALGORITHM_INFO = {
    "Random": "**Rastgele baseline.** Her adımda 10 girdi stratejisinden birini rastgele seçer, "
              "hiçbir şey öğrenmez. Diğer ajanların gerçekten işe yarayıp yaramadığını görmek "
              "için alt sınırdır.",
    "Bandit": "**Multi-Armed Bandit (UCB1).** Her stratejiyi bir kol gibi düşünür ve ortamın "
              "durumuna bakmaz. Hangi stratejinin coverage artırdığını o kod üzerinde deneyerek "
              "öğrenir; az denenen stratejilere de şans verir (keşif-sömürü dengesi). Önceden "
              "eğitim gerekmez.",
    "DQN": "**Deep Q-Network (değer tabanlı).** Sinir ağı, o anki durumda her stratejinin "
           "getireceği coverage artışını (Q değeri) tahmin eder ve yüksek olanı seçer. "
           "HumanEval'in eğitim yarısında önceden eğitildi (Stable-Baselines3).",
    "PPO": "**Proximal Policy Optimization (aktör-kritik).** Aktör ağ, hangi stratejinin "
           "seçileceğinin olasılığını verir; kritik ağ, durumun ne kadar iyi olduğunu tahmin "
           "eder. Politika küçük, kırpılmış adımlarla güncellenir, böylece eğitim kararlı kalır. "
           "HumanEval'in eğitim yarısında önceden eğitildi (Stable-Baselines3).",
}


@st.cache_resource
def build_backends() -> tuple[TestGeneratorBackend, MutationBackend, BatchBackend]:
    """Arka uçları tek yerden üretir: US3 (RL), US5 (mutation) ve US6 (toplu çalıştırma)."""
    generator = RLTestGenerator()
    return generator, MutationEvaluator(), BatchRunner(generator)


def read_upload(uploaded) -> str | None:
    """Yüklenen .py dosyasının metnini döndürür; dosya yoksa ya da UTF-8 değilse None."""
    if uploaded is None:
        return None
    try:
        return uploaded.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError:
        st.error(f"{uploaded.name} UTF-8 biçiminde okunamadı.")
        return None


def pick_source(config: ConfigManager, label: str, key: str) -> str:
    """Örnek seçimi, kod yapıştırma veya .py dosyası yükleme sunar ve kaynak kodu döndürür."""
    samples = config.list_samples()
    options = [s.task_id for s in samples] + ["Özel kod"]
    choice = st.selectbox(label, options, key=f"sel_{key}")
    sample = config.get_sample(choice)
    typed = st.text_area("Python kodu", sample.code if sample else "", height=260, key=f"code_{key}_{choice}")
    uploaded = read_upload(st.file_uploader("veya bir .py dosyası yükleyin", type="py", key=f"up_{key}"))
    if uploaded is not None:
        st.caption("Yüklenen dosya kullanılıyor; yapıştırılan kod yok sayılır.")
        return uploaded
    return typed


def main() -> None:
    """Sayfa düzenini kurar ve sekmeleri çizer."""
    st.set_page_config(page_title="RL ile Otomatik Test Üretimi", page_icon="🧪", layout="wide")
    ui.apply_style()
    ui.show_header()
    config = ConfigManager.get_instance()
    generator, mutation, batch = build_backends()

    with st.sidebar:
        st.header("⚙️ Ayarlar")
        algorithm = st.selectbox("RL algoritması", config.algorithms, index=3,
                                 format_func=lambda name: f"{name} · {ALGORITHM_TYPES[name]}")
        st.info(ALGORITHM_INFO[algorithm])
        st.divider()
        st.markdown("**Nasıl çalışır?**\n\n"
                    "1. Ajan, 10 girdi stratejisinden birini seçer.\n"
                    "2. Seçilen stratejiyle bir test girdisi üretilir ve kod çalıştırılır.\n"
                    "3. Cover rate ne kadar arttıysa ajan o kadar ödül alır.\n"
                    "4. Üretilen testler pytest-cov ile ölçülür.")
        st.caption("US3 (RL), US5 (mutation) ve US6 (toplu test) gerçek modüllerle çalışır.")

    tab_graph, tab_metrics, tab_rl, tab_batch = st.tabs(
        ["📈 Graph (US1)", "📏 Metrikler (US2)", "🎯 Cover Rate & Test (US3-5)", "🗂️ Toplu Test (US6)"])

    with tab_graph:
        code = pick_source(config, "Örnek fonksiyon", "graph")
        mode = st.radio("Görünüm", ["İnteraktif (pyvis)", "Graphviz", "Matplotlib"], horizontal=True)
        if st.button("Graf Oluştur", type="primary"):
            res = GraphService().build_graph(code)
            if res.ok:
                ui.show_graph(res.value, mode)
            else:
                ui.show_error(res.error)

    with tab_metrics:
        service = MetricsService()
        code = pick_source(config, "Örnek fonksiyon", "metric")
        res = service.analyze(code)
        if res.ok:
            ui.show_metrics(res.value)
        else:
            ui.show_error(res.error)
        with st.expander("İki kodu karşılaştır"):
            other = pick_source(config, "Karşılaştırılacak kod (B)", "metric_b")
            cmp_res = service.compare(code, other)
            if cmp_res.ok:
                ui.show_comparison(cmp_res.value)
            else:
                ui.show_error(cmp_res.error)

    with tab_rl:
        code = pick_source(config, "Örnek fonksiyon", "rl")
        source_mode = st.radio("Test kaynağı", ["RL ile üret", "Kendi test kodumu çalıştır"], horizontal=True)
        if source_mode == "RL ile üret":
            if st.button("Test Üret ve Ölç", type="primary"):
                error = validate_source(code)
                if error:
                    ui.show_error(error)
                else:
                    result = generator.generate(code, algorithm)
                    if result.test_count == 0:
                        st.warning("Bu kod için test üretilemedi: modül düzeyinde test edilebilir bir "
                                   "fonksiyon bulunamadı, kod çalışırken hata verdi ya da zaman aşımına uğradı.")
                    ui.show_coverage(result)
                    if result.test_count:
                        st.subheader("Mutation / Performans")
                        ui.show_mutation(mutation.evaluate(code, result.generated_test_code))
        else:
            st.caption("Fonksiyonu import etmeden doğrudan adıyla çağırın; kod ve test birlikte çalıştırılır.")
            own_tests = st.text_area("Test kodu (pytest)", "def test_ornek():\n    assert True\n",
                                     height=200, key="own_tests")
            uploaded_tests = read_upload(st.file_uploader("veya bir test .py dosyası yükleyin", type="py",
                                                          key="up_tests"))
            if uploaded_tests is not None:
                st.caption("Yüklenen test dosyası kullanılıyor; yapıştırılan test kodu yok sayılır.")
                own_tests = uploaded_tests
            if st.button("Kendi Testimi Çalıştır", type="primary"):
                error = validate_source(code) or validate_source(own_tests)
                if error:
                    ui.show_error(error)
                else:
                    result, failed = run_user_tests(code, own_tests)
                    if result.test_count == 0:
                        st.warning("Hiç test çalıştırılamadı: test fonksiyonu bulunamadı, "
                                   "kod hata verdi ya da zaman aşımı oldu.")
                    ui.show_coverage(result)
                    if failed:
                        st.warning(f"Başarısız testler: {', '.join(failed)}")
                    st.subheader("Mutation / Performans")
                    ui.show_mutation(mutation.evaluate(code, own_tests))

    with tab_batch:
        names = st.multiselect("Veri setleri", config.dataset_names, default=config.dataset_names[:1])
        limit = st.number_input("Örnek sayısı (alt küme)", 1, 5000, 50)
        if st.button("Toplu Çalıştır", type="primary") and names:
            ui.show_batch([batch.run(n, int(limit), algorithm) for n in names])


if __name__ == "__main__":
    main()
