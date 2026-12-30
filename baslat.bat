@echo off
cd /d "%~dp0"

if not exist .venv (
  echo Sanal ortam olusturuluyor...
  python -m venv .venv || goto hata
)
call .venv\Scripts\activate.bat

if not exist .venv\.kurulum_tamam (
  echo Paketler kuruluyor, ilk seferde birkac dakika surer...
  pip install -r requirements.txt || goto hata
  echo ok> .venv\.kurulum_tamam
)

echo Uygulama aciliyor: http://localhost:8501  (kapatmak icin Ctrl+C)
python -m streamlit run ui/app.py
goto :eof

:hata
echo Kurulum basarisiz oldu.
pause
