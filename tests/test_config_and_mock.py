"""Testler: Singleton, şema doğrulaması ve mock adapter."""
import pytest

from core.config_manager import ConfigManager
from models.schemas import RLTestResult
from services.mock_adapter import MockBatchRunner, MockMutationEvaluator, MockTestGenerator


def test_singleton_same_instance():
    assert ConfigManager() is ConfigManager.get_instance()


def test_samples_and_algorithms():
    cfg = ConfigManager()
    assert cfg.get_sample("HumanEval/0").entry_point == "has_close_elements"
    assert cfg.algorithms == ["Random", "Bandit", "DQN", "PPO"]


def test_schema_validation():
    with pytest.raises(ValueError):
        RLTestResult("", 1, 120.0)


def test_mock_is_deterministic_and_valid():
    code = ConfigManager().get_sample("HumanEval/3").code
    a = MockTestGenerator().generate(code, "PPO")
    assert a == MockTestGenerator().generate(code, "PPO")
    assert set(a.covered_lines).isdisjoint(a.missed_lines)
    assert MockMutationEvaluator().evaluate(code, a.generated_test_code).total_mutants >= 4
    assert MockBatchRunner().run("HumanEval", 20).sample_count == 20
