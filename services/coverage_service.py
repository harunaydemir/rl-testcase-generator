"""US3 – Üretilen testi pytest-cov ile çalıştırıp cover rate'i okur."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import coverage

from models.schemas import RLTestResult

_PROLOGUE = (
    "import solution as _solution\n"
    "globals().update({k: v for k, v in vars(_solution).items()"
    " if not k.startswith(('__', 'test', 'Test'))})\n\n"
)


@dataclass
class CoverageReport:
    """pytest-cov çalıştırmasının özeti."""

    cover_rate: float = 0.0
    covered_lines: List[int] = field(default_factory=list)
    missed_lines: List[int] = field(default_factory=list)
    passed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)


def executable_lines(source: str) -> List[int]:
    """coverage.py'nin çalıştırılabilir saydığı satırlar."""
    with tempfile.TemporaryDirectory(prefix="rl_") as folder:
        path = Path(folder, "solution.py")
        path.write_text(source, encoding="utf-8", newline="\n")
        cov = coverage.Coverage(data_file=None, config_file=False)
        return list(cov.analysis2(str(path))[1])


class CoverageService:
    """Kaynak kod ile testi geçici klasörde birlikte çalıştırır."""

    def __init__(self, timeout_s: float = 60.0) -> None:
        self.timeout_s = timeout_s

    def measure(self, source: str, test_code: str) -> CoverageReport:
        """Satır coverage'ını ve geçen/kalan testleri döndürür."""
        try:
            ast.parse(source)
        except (SyntaxError, ValueError):
            return CoverageReport()
        with tempfile.TemporaryDirectory(prefix="rl_", ignore_cleanup_errors=True) as name:
            folder = Path(name)
            for file, text in (("solution.py", source), ("test_generated.py", _PROLOGUE + test_code),
                               ("pytest.ini", "[pytest]\n"), (".coveragerc", "[run]\n")):
                (folder / file).write_text(text, encoding="utf-8", newline="\n")
            self._run_pytest(folder)
            return self._read(folder, source)

    def _run_pytest(self, folder: Path) -> None:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("COV_", "COVERAGE_", "PYTEST_"))}
        env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   "test_generated.py", "--cov=solution", "--cov-config=.coveragerc",
                   "--cov-report=json:cov.json", "--junitxml=report.xml"]
        try:
            subprocess.run(command, cwd=folder, env=env, timeout=self.timeout_s,
                           stdin=subprocess.DEVNULL, capture_output=True, check=False)
        except subprocess.TimeoutExpired:
            return

    @staticmethod
    def _read(folder: Path, source: str) -> CoverageReport:
        report = CoverageReport()
        if (folder / "report.xml").is_file():
            for case in ET.parse(folder / "report.xml").iter("testcase"):
                bad = case.find("failure") is not None or case.find("error") is not None
                (report.failed if bad else report.passed).append(case.get("name", ""))
        data = {}
        if (folder / "cov.json").is_file():
            files = json.loads((folder / "cov.json").read_text(encoding="utf-8"))["files"]
            data = files.get("solution.py", {})
        report.covered_lines = data.get("executed_lines", [])
        report.missed_lines = data.get("missing_lines") if data else executable_lines(source)
        total = len(report.covered_lines) + len(report.missed_lines)
        report.cover_rate = round(100 * len(report.covered_lines) / total, 2) if total else 0.0
        return report


def run_user_tests(source: str, test_code: str,
                   service: "CoverageService | None" = None) -> Tuple[RLTestResult, List[str]]:
    """US3: Kullanıcının kendi test koduyla cover rate hesabı; (sonuç, kalan testler) döner."""
    report = (service or CoverageService(timeout_s=20.0)).measure(source, test_code)
    result = RLTestResult(test_code, len(report.passed) + len(report.failed), report.cover_rate,
                          report.covered_lines, report.missed_lines, "Kullanıcı testi")
    return result, report.failed
