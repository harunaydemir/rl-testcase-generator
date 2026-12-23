"""US3: kullanıcının kendi test koduyla cover rate hesabı (TC-15..TC-17)."""
from services.coverage_service import run_user_tests

SIGN = "def sign(n: int) -> int:\n    if n < 0:\n        return -1\n    return 1\n"


def test_tc15_user_tests_measure_cover_rate():
    result, failed = run_user_tests(SIGN, "def test_a():\n    assert sign(5) == 1\n")
    assert (result.cover_rate, result.test_count, failed) == (75.0, 1, [])
    assert result.algorithm_used == "Kullanıcı testi"


def test_tc16_user_tests_report_failures():
    result, failed = run_user_tests(SIGN, "def test_a():\n    assert sign(5) == 99\n")
    assert failed == ["test_a"] and result.test_count == 1


def test_tc17_user_tests_cover_all_branches():
    tests = "def test_a():\n    assert sign(-3) == -1\n\n\ndef test_b():\n    assert sign(2) == 1\n"
    result, failed = run_user_tests(SIGN, tests)
    assert result.cover_rate == 100.0 and result.test_count == 2 and failed == []
