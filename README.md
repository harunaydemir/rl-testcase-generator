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
| US3 | RL (Random, Bandit, DQN, PPO) ile test üretimi ve cover rate; ayrıca kullanıcının kendi kod ve test dosyasını (yapıştırma veya `.py` yükleme) çalıştırma | Tamamlandı |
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

Kod ve test kodu yapıştırılabilir ya da `.py` dosyası olarak yüklenebilir. Kendi test kodunu yazarken fonksiyonu import etmeden doğrudan adıyla çağırın (örnek: `assert has_close_elements([1.0, 2.0], 0.5) is False`).

## RL sonuçları

Random, Bandit, DQN ve PPO ajanları coverage artışını ödül olarak kullanır, LLM kullanılmaz. Deney tabloları (10 seed ortalaması, %95 güven aralığı, mutation score) [docs/rl_sonuclar.md](docs/rl_sonuclar.md) dosyasındadır. Eğitimde hiç görülmeyen 67 kodluk bağımsız veri setinde dört ajan da yaklaşık %96 cover rate'e ulaşır (Random %96,74, Bandit %96,00, DQN %95,54, PPO %96,23); RL bu sette rastgele ajandan ayrışmaz. Özet: HumanEval'de DQN ve PPO, küçük bütçelerde (5–10 çağrı) rastgele ajana göre yaklaşık 1–1,5 puan daha yüksek cover rate verir, bütçe 20'de fark azalır; TestGenEval ve TestGenEvalLite alt kümelerinde fark güven aralığı içinde kalır.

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

### Arayüz

#### US1 – Kod grafı
Fonksiyonlar, döngüler, koşullar, çağrılar ve dönüş noktaları düğüm olarak gösterilir. Aynı graf Graphviz ve Matplotlib görünümleriyle de çizilebilir.

<p align="center"><img src="docs/ekran_goruntuleri/01_graf_us1.jpg" alt="US1 kod grafı" width="880"></p>

#### US2 – Kod metrikleri ve karşılaştırma
14 metrik (LOC, Halstead, karmaşıklık vb.) Türkçe ve İngilizce adlarıyla listelenir; iki kod yan yana karşılaştırılır.

<p align="center"><img src="docs/ekran_goruntuleri/02_metrik_karsilastirma_us2.jpg" alt="US2 metrik karşılaştırma" width="880"></p>

#### US3 · US4 · US5 – RL ile test üretimi
DQN ajanı 3 test üretti: cover rate %100, mutation score %66,67 (6 mutantın 4'ü yakalandı), derlenme oranı %100.

<p align="center"><img src="docs/ekran_goruntuleri/03_rl_dqn_cover_rate_us3_us4_us5.jpg" alt="RL ile test üretimi" width="880"></p>

#### US3 – Kendi test kodunu çalıştırma
Kullanıcının yazdığı test, kodla birlikte çalıştırılır: cover rate %100, 2 test, mutation score %83,33.

<p align="center"><img src="docs/ekran_goruntuleri/04_kendi_test_kodu_us3.jpg" alt="Kendi test kodu" width="880"></p>

#### US6 – Toplu test ve CSV rapor
HumanEval'den 5 örnek çalıştırıldı; veri seti bazlı sonuç tablosu CSV olarak indirilebilir.

<p align="center"><img src="docs/ekran_goruntuleri/05_toplu_test_us6.jpg" alt="Toplu test" width="880"></p>

---

### Test ve kalite

#### Kapsama
`core`, `models` ve `services` için satır kapsaması %97, dal kapsaması %91 (55 test).

<p align="center"><img src="docs/ekran_goruntuleri/08_kapsama_tablosu.jpg" alt="Kapsama tablosu" width="880"></p>

#### SonarCloud
Quality Gate: **Passed**. Security, Reliability ve Maintainability notları A, tekrar eden kod %0.

<p align="center"><img src="docs/ekran_goruntuleri/09_sonarcloud_overall.jpg" alt="SonarCloud özet" width="880"></p>

<details>
<summary><b>Tüm testlerin çıktısı (pytest -v, 55 passed)</b></summary>
<br>

<p align="center"><img src="docs/ekran_goruntuleri/06_pytest_v_bolum1.jpg" alt="pytest -v bölüm 1" width="880"></p>

<p align="center"><img src="docs/ekran_goruntuleri/07_pytest_v_bolum2.jpg" alt="pytest -v bölüm 2" width="880"></p>

</details>

<details>
<summary><b>SonarCloud Issues sayfası</b></summary>
<br>

<p align="center"><img src="docs/ekran_goruntuleri/10_sonarcloud_issues.jpg" alt="SonarCloud issues" width="880"></p>

</details>

---

### Proje yönetimi

#### Task board
17 görevin tamamı tamamlandı.

<p align="center"><img src="docs/ekran_goruntuleri/11_task_board.jpg" alt="Task board" width="880"></p>


## Proje yapısı

```
core/        Yapılandırma (Singleton ConfigManager) ve girdi doğrulama
models/      Veri sözleşmeleri (dataclass): RLTestResult, MutationAndPerfResult, ...
services/    GraphService, MetricsService, CoverageService, RLTestGenerator,
             MutationEvaluator, BatchRunner ve soyut arayüzler
rl/          Gymnasium ortamı, ajanlar (Random, Bandit, DQN, PPO), eğitim ve deney betikleri
ui/          Streamlit uygulaması ve bileşenleri
tests/       pytest birim ve beyaz kutu testleri
data/        HumanEval, TestGenEval, TestGenEvalLite alt kümeleri ve 67 kodluk veri seti (jsonl)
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
- `67_Python_Code_Small_DataSet` (67 örnek) bağımsız dış test olarak projeye dahildir; `67Python/49` örneği kaynak veride sözdizimi hatası içerir ve toplu testte ortalamaya %0 cover olarak girer.
- RL ajanları HumanEval'in çift numaralı görevlerinde eğitilmiştir; bu yüzden HumanEval tamamen bağımsız bir dış test seti değildir. Değerlendirme, eğitimde görülmeyen tek numaralı görevler ile TestGenEval ve TestGenEvalLite alt kümelerinde yapılmıştır.
- Mutation operatörleri basit AST dönüşümleridir; davranışı değiştirmeyen (eşdeğer) mutantlar skoru düşürebilir.
- Toplu Test'te örnek başına yaklaşık 5–10 saniye sürer; denemeler için küçük örnek sayısı önerilir.
