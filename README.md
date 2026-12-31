# RL TestCase Generator — Reinforcement Learning ile Otomatik TestCase Hazırlama

Yazılım Sınama (YZM 320) dersi Proje I çalışması. LLM kullanmadan Pekiştirmeli Öğrenme (Bandit, DQN, PPO) ile otomatik pytest testi üreten, kod grafı ve metrik analizi yapan, cover rate ve mutation score ölçen ve veri setleri üzerinde toplu deney yapabilen bir Streamlit uygulaması.

**Ekip:** Harun Aydemir, Çağan Enes Şimşek, Çınar Can Mızrak
**Görev takibi:** GitHub Projects task board

## Mimari ve Teknoloji Yığını

Uygulama katmanlı mimari ve Singleton tasarım kalıbı (`ConfigManager`) ile geliştirildi. Test üretimi, mutation testi ve toplu çalıştırma soyut arayüzler üzerinden bağlanır.

- **Arayüz:** Streamlit
- **Analiz:** `ast`, NetworkX, radon, pyvis, Graphviz, Matplotlib
- **RL:** Gymnasium, Stable-Baselines3 (DQN, PPO), UCB1 Bandit
- **Test ve kalite:** pytest, pytest-cov, SonarCloud

## Klasör Yapısı

```
core/        Yapılandırma (ConfigManager) ve girdi doğrulama
models/      Veri modelleri (schemas.py)
services/    Graf, metrik, coverage, RL test üretimi, mutation ve toplu test servisleri
rl/          Gymnasium ortamı, ajanlar, eğitilmiş politikalar, eğitim ve deney betikleri
ui/          Streamlit uygulaması ve bileşenleri
data/        Değerlendirme veri setleri (jsonl)
tests/       pytest birim ve white box testleri
docs/        Proje raporu, sözleşme, STD, RL sonuçları
```

## Kullanıcı Hikâyeleri

**US1 – Kod grafı:** Fonksiyon, koşul, döngü, return ve çağrı ilişkileri graf olarak gösterilir. pyvis (etkileşimli), Graphviz ve Matplotlib görünümleri vardır.

**US2 – Kod metrikleri:** radon ile 14 metrik (LOC, Halstead, Cyclomatic Complexity, Maintainability Index vb.) hesaplanır; iki kod karşılaştırılabilir.

**US3 ve US4 – Cover rate ve test sayısı**

- **RL modu:** Random, Bandit, DQN veya PPO ajanı girdi stratejisi seçer, ödülünü coverage artışından alır ve pytest testleri üretir. Beklenen değer kodun o anki çıktısıdır (regresyon testi).
- **Manuel mod:** Proje kodu ve test kodu yapıştırılır ya da `.py` dosyasından yüklenir. Fonksiyonlar import edilmeden adıyla çağrılır.

**US5 – Mutation, süre ve derlenme:** Aritmetik, karşılaştırma, mantık operatörleri ve sabitler değiştirilerek en fazla 20 mutant üretilir. Mutation score, test çalışma süresi ve derlenme oranı raporlanır.

**US6 – Toplu test:** Seçilen veri setleri toplu çalıştırılır, veri seti bazlı sonuç tablosu CSV olarak indirilir.

## Veri Setleri

| Veri seti | Örnek | Rol |
|---|---|---|
| HumanEval | 164 | 82 çift numaralı görev eğitim, 82 tek numaralı görev test |
| TestGenEval (alt küme) | 30 | Değerlendirme |
| TestGenEvalLite (alt küme) | 30 | Değerlendirme |
| 67 Python Code Small | 67 | Bağımsız dış test |

TestGenEval alt kümelerine yalnızca tek başına çalışabilen dosyalar alınmıştır (`veri_hazirla.py`).

## Sonuçlar

Cover rate (%). İlk üç satır 20 çağrılık bütçe ve 10 seed ortalamasıdır; 67 kodluk set tek çalıştırmadır.

| Veri seti | Random | Bandit | DQN | PPO |
|---|---|---|---|---|
| HumanEval (test yarısı) | 95,44 | 96,04 | 96,29 | 95,73 |
| TestGenEval | 34,35 | 34,55 | 34,41 | 34,28 |
| TestGenEvalLite | 36,80 | 37,00 | 36,55 | 36,33 |
| 67 Python Code Small | 96,74 | 96,00 | 95,54 | 96,23 |

RL ajanlarının farkı en çok HumanEval'de küçük bütçelerde görülür (5 çağrıda DQN %92,70, Random %91,22). TestGenEval alt kümelerinde ve 67 kodluk sette rastgele ajandan belirgin bir ayrışma yoktur. Tüm tablolar: [docs/rl_sonuclar.md](docs/rl_sonuclar.md)

## Neler Yaptık

| Ad Soyad | Yaptıkları |
|---|---|
| Harun Aydemir | US1, US2, US4, Streamlit arayüzü, task board, sözleşme, SonarCloud analizi, white box testi |
| Çağan Enes Şimşek | US3 (RL ile test üretimi ve cover rate), arayüz güncellemesi, başlatma dosyaları, white box testi |
| Çınar Can Mızrak | US5, US6, test dokümanı (STD), white box testi |

## Kurulum, Çalıştırma ve Testler

Python 3.11 veya 3.12 gerekir.

### 1. Sanal ortam ve bağımlılıklar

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

### 2. Uygulamayı çalıştırma

```bash
streamlit run ui/app.py
```

Arayüz `http://localhost:8501` adresinde açılır. Alternatif olarak Windows'ta `baslat.bat`, macOS'ta `baslat.command` kullanılabilir.

### 3. Testler

```bash
pytest -q
pytest --cov=core --cov=models --cov=services --cov-report=term-missing
```

55 test geçiyor; satır kapsaması %97, dal kapsaması %91. SonarCloud Quality Gate: Passed.

## Bilinen Sınırlar

- **Güvenlik:** Kod ayrı bir süreçte çalışır ama bu güvenli bir sandbox değildir. Yalnızca güvenilen kod çalıştırılmalıdır.
- **Veri setleri:** TestGenEval alt kümeleri setin tamamını temsil etmez.
- **67 kodluk set:** `67Python/49` örneğinde sözdizimi hatası vardır ve ortalamaya %0 olarak girer.
- **Mutation:** Davranışı değiştirmeyen (eşdeğer) mutantlar skoru düşürebilir.
