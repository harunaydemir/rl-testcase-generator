"""US3 testleri (TC-07..TC-14) ve white box testi (WB-02)."""
import random

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from core.config_manager import ConfigManager
from rl.agents import BanditAgent, make_agent
from rl.env import CoverageEnv, GeneratedCase
from rl.inputs import STRATEGIES, InputGenerator, find_targets
from services.coverage_service import CoverageService
from services.mutation_service import MutationEvaluator
from services.rl_service import RLTestGenerator, render_tests

SIGN = "def sign(n: int) -> int:\n    if n < 0:\n        return -1\n    return 1\n"


def test_tc07_coverage_service_reads_pytest_cov():
    report = CoverageService().measure(SIGN, "def test_a():\n    assert sign(5) == 1\n")
    assert (report.cover_rate, report.covered_lines, report.missed_lines) == (75.0, [1, 2, 4], [3])
    assert report.passed == ["test_a"] and report.failed == []


def test_tc08_coverage_service_reports_failing_test():
    report = CoverageService().measure(SIGN, "def test_a():\n    assert sign(5) == 9\n")
    assert report.failed == ["test_a"]


def test_tc09_env_follows_gymnasium_api_and_rewards_coverage_gain():
    env = CoverageEnv([SIGN], budget=5)
    try:
        check_env(env, skip_render_check=True)
        env.reset(seed=0)
        start = env.cover_rate
        rewards = [env.step(STRATEGIES.index(s))[1] for s in ("negative", "large")]
        assert rewards == [0.5, 0.25]
        assert start + 100 * sum(rewards) == env.cover_rate == 100.0
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ConfigManager().algorithms)
def test_tc10_generator_contract(algorithm):
    generator = RLTestGenerator()
    result = generator.generate(SIGN, algorithm)
    assert result.algorithm_used == algorithm and result.cover_rate == 100.0
    assert result.missed_lines == [] and result.test_count == result.generated_test_code.count("def test_")
    assert result == generator.generate(SIGN, algorithm)
    assert MutationEvaluator().evaluate(SIGN, result.generated_test_code).compilation_rate == 100.0


@pytest.mark.parametrize("source", ["", "def f(:\n", "x = 1\n"])
def test_tc11_code_without_testable_function(source):
    assert RLTestGenerator().generate(source, "Bandit").test_count == 0


def test_tc12_side_effects_and_infinite_loops_are_discarded(tmp_path):
    victim = tmp_path / "dosya.txt"
    victim.write_text("x", encoding="utf-8")
    source = (f"import os\ndef wipe(n: int):\n    os.remove({str(victim)!r})\n"
              "def spin(n: int):\n    while True:\n        n += 1\n")
    assert RLTestGenerator(budget=6).generate(source, "Random").test_count == 0
    assert victim.exists()


def test_tc13_bandit_prefers_rewarding_action():
    agent = BanditAgent(3, seed=0)
    for _ in range(60):
        action = agent.act(np.zeros(1))
        agent.learn(action, 1.0 if action == 1 else 0.0)
    assert agent.counts.argmax() == 1
    with pytest.raises(ValueError):
        make_agent("Yok", 3, 0)


def test_tc14_mutate_skips_empty_argument_lists():
    target = find_targets("def f(a=1):\n    return a\n")[0]
    inputs = InputGenerator({"number": [], "text": []}, random.Random(0))
    for _ in range(30):
        assert len(inputs.arguments(target, "mutate", [[], [5], []])) == 1
        assert len(inputs.arguments(target, "mutate", [[]])) <= 1


def test_wb02_render_tests_all_branches():
    """White box: render_tests içindeki dört dalın her biri bir kez çalışır."""
    target = find_targets("def f(a):\n    return a\n")[0]
    cases = [GeneratedCase(target, "f(0)", None, "ZeroDivisionError", 0.1),
             GeneratedCase(target, "f(1)", None, None, 0.0),
             GeneratedCase(target, "f(2)", "True", None, 0.0),
             GeneratedCase(target, "f(3)", "[3]", None, 0.0)]
    raised, plain, identity, equality = render_tests(cases).split("\n\n\n")
    assert "except Exception as exc:" in raised and "== 'ZeroDivisionError'" in raised
    assert plain == "def test_f_2():\n    f(1)"
    assert identity.endswith("assert f(2) is True")
    assert equality.strip().endswith("assert f(3) == [3]")
    assert render_tests([]) == ""
