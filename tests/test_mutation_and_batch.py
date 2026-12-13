"""US5 / US6 testleri (TC-01..TC-06) ve white box testi (WB-01)."""
from services.batch_service import BatchRunner
from services.mutation_service import MutationEvaluator, generate_mutants, split_tests

CODE = "def add(a, b):\n    return a + b\n"
TEST = "def test_add():\n    assert add(2, 3) == 5\n"


def test_tc01_plus_is_mutated_to_minus():
    assert generate_mutants(CODE) == ["def add(a, b):\n    return a - b"]


def test_tc02_strong_test_kills_mutant():
    r = MutationEvaluator().evaluate(CODE, TEST)
    assert (r.killed_mutants, r.total_mutants, r.mutation_score) == (1, 1, 100.0)
    assert r.compilation_rate == 100.0 and r.execution_time_ms >= 0


def test_tc03_weak_test_lets_mutant_survive():
    r = MutationEvaluator().evaluate(CODE, "def test_add():\n    add(0, 0)\n")
    assert r.killed_mutants == 0 and r.mutation_score == 0.0


def test_tc04_broken_test_lowers_compilation_rate():
    r = MutationEvaluator().evaluate(CODE, TEST + "def test_bad(:\n    pass\n")
    assert r.compilation_rate == 50.0 and r.mutation_score == 100.0


def test_tc05_infinite_loop_mutant_is_killed_by_timeout():
    code = "def down(n):\n    while n > 0:\n        n -= 1\n    return n\n"
    r = MutationEvaluator(timeout_s=1.0).evaluate(code, "def test_down():\n    down(3)\n")
    assert r.killed_mutants >= 1


def test_tc06_batch_averages_dataset(tmp_path):
    row = '{"task_id": "T/1", "entry_point": "add", "code": "def add(a, b):\\n    return a + b\\n"}\n'
    (tmp_path / "mini.jsonl").write_text(row * 2, encoding="utf-8")
    runner = BatchRunner(data_dir=tmp_path)
    assert runner.run("mini").sample_count == 2
    assert runner.run("mini", 1).sample_count == 1
    assert runner.run("yok").sample_count == 0


def test_wb01_split_tests_all_branches():
    """White box: split_tests içindeki her dal en az bir kez çalışır."""
    assert split_tests("   ") == []                       # boş kod
    assert split_tests("x = 1") == ["x = 1"]              # test fonksiyonu yok
    code = "import math\n@dec\ndef test_a():\n    pass\nasync def test_b():\n    pass"
    first, second = split_tests(code)                     # başlık, dekoratör, gövde
    assert first == "import math\n@dec\ndef test_a():\n    pass"
    assert second == "import math\nasync def test_b():\n    pass"
