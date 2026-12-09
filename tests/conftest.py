"""Testlerde proje kökünü import yoluna ekler."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
