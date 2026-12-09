"""Servislerin ortak kullandığı kaynak kod doğrulama / hata dönüştürme yardımcıları."""
from __future__ import annotations

import ast
from typing import Callable, Optional, TypeVar

from models.schemas import AnalysisError, ServiceResult

T = TypeVar("T")


def validate_source(source: str) -> Optional[AnalysisError]:
    """Kaynak kodu boşluk ve sözdizimi açısından denetler.

    Returns:
        Sorun yoksa None, aksi halde anlamlı bir `AnalysisError`.
    """
    if not isinstance(source, str) or not source.strip():
        return AnalysisError("empty", "Analiz edilecek kod boş.")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return AnalysisError(
            "syntax", f"Sözdizimi hatası: {exc.msg}", exc.lineno, exc.offset
        )
    except Exception as exc:  # noqa: BLE001 - ValueError (null byte) vb.
        return AnalysisError("syntax", f"Kod ayrıştırılamadı: {exc}")
    return None


def safe_run(source: str, func: Callable[[str], T]) -> ServiceResult[T]:
    """`func(source)` çağrısını doğrulama + try/except ile güvenli sarar."""
    error = validate_source(source)
    if error:
        return ServiceResult(error=error)
    try:
        return ServiceResult(value=func(source))
    except ImportError as exc:
        return ServiceResult(error=AnalysisError(
            "dependency", f"Gerekli kütüphane bulunamadı: {exc}"))
    except Exception as exc:  # noqa: BLE001
        return ServiceResult(error=AnalysisError(
            "unexpected", f"Beklenmeyen hata: {type(exc).__name__}: {exc}"))
