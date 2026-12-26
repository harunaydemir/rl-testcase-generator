# RL ile Otomatik TestCase Hazırlama

Yazılım Sınama (YZM 320) dersi Proje I çalışması. Uygulama, Python kodları için kod grafı ve kod metrikleri üretir; Reinforcement Learning (RL) ile otomatik test kodu oluşturup cover rate, test sayısı, mutation score, çalışma süresi ve derlenme oranını hesaplar; veri setlerini toplu test eder. Arayüz Streamlit ile yazılmıştır.

## Ekip

| Ad Soyad | Sorumluluk |
|---|---|
| Harun Aydemir | US1 graf, US2 metrikler, US4 cover rate / test sayısı gösterimi, Streamlit arayüzü, task board, sözleşme, SonarQube, white box testi |
| Çağan Enes Şimşek | US3 RL ile test üretimi ve cover rate hesabı, white box testi |
| Çınar Can Mızrak | US5 mutation score / çalışma süresi / compilation rate, US6 toplu çalıştırma, STD, white box testi |

## Özellikler

| Kullanıcı Hikâyesi | Açıklama | Durum |
|---|---|---|
| US1 | Python kodunu graf olarak gösterme (pyvis, Graphviz, Matplotlib) | Tamamlandı |
| US2 | Radon ile 14 kod metriği, iki kodu karşılaştırma | Tamamlandı |
| US3 | RL (Random, Bandit, DQN, PPO) ile test üretimi ve cover rate; ayrıca kullanıcının kendi test kodunu çalıştırma | Tamamlandı |
| US4 | Cover rate ve test sayısı gösterimi | Tamamlandı |
| US5 | Mutation score, çalışma süresi, compilation rate | Tamamlandı |
| US6 | Veri setlerinin toplu çalıştırılması, veri seti bazlı rapor (CSV indirilebilir) | Tamamlandı |

## Kurulum

Python 3.11 veya 3.12 gerekir.

```bash
git clone https://github.com/harunaydemir/rl-testcase-generator
cd rl-testcase-generator

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

İlk kurulum PyTorch dahil büyük paketler indirdiği için birkaç dakika sürer. Graphviz görünümü tarayıcıda çizildiği için ek program gerekmez.

## Çalıştırma

```bash
streamlit run ui/app.py
```

Tarayıcıda `http://localhost:8501` açılır. Dört sekme vardır:

1. **Graph (US1):** Örnek veya yapıştırılan kodun grafı (üç görünüm)
2. **Metrikler (US2):** 14 metrik tablosu ve iki kodun karşılaştırması
3. **Cover Rate & Test (US3-5):** "RL ile üret" veya "Kendi test kodumu çalıştır" seçeneği; cover rate, test sayısı, mutation score, çalışma süresi, compilation rate
4. **Toplu Test (US6):** Veri seti bazlı toplu sonuç tablosu ve CSV raporu

Kendi test kodunu yazarken fonksiyonu import etmeden doğrudan adıyla çağırın (örnek: `assert has_close_elements([1.0, 2.0], 0.5) is False`).

## RL sonuçları

Random, Bandit, DQN ve PPO ajanları coverage artışını ödül olarak kullanır, LLM kullanılmaz. Deney tabloları (10 seed ortalaması, %95 güven aralığı, mutation score) [docs/rl_sonuclar.md](docs/rl_sonuclar.md) dosyasındadır. Özet: HumanEval'de DQN ve PPO, küçük bütçelerde (5–10 çağrı) rastgele ajana göre yaklaşık 1–1,5 puan daha yüksek cover rate verir, bütçe 20'de fark azalır; TestGenEval ve TestGenEvalLite alt kümelerinde fark güven aralığı içinde kalır.

## Testler ve kalite

```bash
pytest -q
pytest --cov=core --cov=models --cov=services --cov-report=term-missing
```

- 55 birim testi geçiyor; core, models ve services için satır kapsaması %97, dal kapsaması %91
- SonarCloud Quality Gate: Passed (Security A, Reliability A, Maintainability A, tekrar eden kod %0)
- STD (Yazılım Test Dokümanı): [docs/STD_US5_US6.docx](docs/STD_US5_US6.docx)

White box testleri:

| Kod | Yazar | Test | Hedef |
|---|---|---|---|
| WB-01 | Çınar | `test_wb01_split_tests_all_branches` | `mutation_service.split_tests` |
| WB-02 | Çağan | `test_wb02_render_tests_all_branches` | RL `render_tests` |
| WB-03 | Harun | `test_wb03_visit_call_all_branches` | `GraphService` `visit_Call` ve `_add_edge` |

## Ekran görüntüleri

| | |
|---|---|
| ![Graf](docs/ekran_goruntuleri/01_graf_us1.jpg) | ![Metrikler](docs/ekran_goruntuleri/02_metrik_karsilastirma_us2.jpg) |
| ![RL ile test üretimi](docs/ekran_goruntuleri/03_rl_dqn_cover_rate_us3_us4_us5.jpg) | ![Kendi test kodu](docs/ekran_goruntuleri/04_kendi_test_kodu_us3.jpg) |
| ![Toplu test](docs/ekran_goruntuleri/05_toplu_test_us6.jpg) | ![Kapsama](docs/ekran_goruntuleri/08_kapsama_tablosu.jpg) |
| ![SonarCloud](docs/ekran_goruntuleri/09_sonarcloud_overall.jpg) | ![Task board](docs/ekran_goruntuleri/11_task_board.jpg) |

## Proje yapısı

```
core/        Yapılandırma (Singleton ConfigManager) ve girdi doğrulama
models/      Veri sözleşmeleri (dataclass): RLTestResult, MutationAndPerfResult, ...
services/    GraphService, MetricsService, CoverageService, RLTestGenerator,
             MutationEvaluator, BatchRunner ve soyut arayüzler
rl/          Gymnasium ortamı, ajanlar (Random, Bandit, DQN, PPO), eğitim ve deney betikleri
ui/          Streamlit uygulaması ve bileşenleri
tests/       pytest birim ve beyaz kutu testleri
data/        HumanEval, TestGenEval, TestGenEvalLite alt kümeleri (jsonl)
docs/        STD, RL sonuçları, sözleşme, ekran görüntüleri
```

## Modül arayüzleri

| Arayüz | Metot | Dönüş tipi | Uygulayan |
|---|---|---|---|
| `TestGeneratorBackend` | `generate(source_code, algorithm)` | `RLTestResult` | `RLTestGenerator` |
| `MutationBackend` | `evaluate(source_code, test_code)` | `MutationAndPerfResult` | `MutationEvaluator` |
| `BatchBackend` | `run(dataset_name, sample_limit=None)` | `BatchDatasetResult` | `BatchRunner` |

## Bilinen sınırlamalar

- TestGenEval ve TestGenEvalLite için 30'ar örneklik alt küme kullanılır; yalnızca tek başına çalışabilen dosyalar seçilmiştir ve setin tamamını temsil etmez (`veri_hazirla.py`).
- `67_Python_Code_Small_DataSet` verisi projeye dahil edilmemiştir; aynı `data/<ad>.jsonl` biçimiyle eklenebilir.
- Mutation operatörleri basit AST dönüşümleridir; davranışı değiştirmeyen (eşdeğer) mutantlar skoru düşürebilir.
- Toplu Test'te örnek başına yaklaşık 5–10 saniye sürer; denemeler için küçük örnek sayısı önerilir.
