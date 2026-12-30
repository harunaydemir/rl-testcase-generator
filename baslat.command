#!/bin/bash
cd "$(dirname "$0")" || exit 1

PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
if [ -z "$PY" ]; then
  echo "Python bulunamadı. Kurulum: brew install python@3.12"
  read -r -p "Kapatmak için Enter'a basın..."
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Sanal ortam oluşturuluyor..."
  "$PY" -m venv .venv || exit 1
fi
source .venv/bin/activate

if [ ! -f .venv/.kurulum_tamam ] || [ requirements.txt -nt .venv/.kurulum_tamam ]; then
  echo "Paketler kuruluyor (ilk seferde birkaç dakika sürer)..."
  pip install -r requirements.txt && touch .venv/.kurulum_tamam || {
    read -r -p "Kurulum başarısız. Kapatmak için Enter'a basın..."
    exit 1
  }
fi

echo "Uygulama açılıyor: http://localhost:8501  (kapatmak için Ctrl+C)"
python -m streamlit run ui/app.py
