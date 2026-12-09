"""Ek white box testler: hata dalları, kenar durumlar ve çıktı biçimleri."""
import pytest

from core.config_manager import ConfigManager
from core.validation import safe_run, validate_source
from models.schemas import CodeSample, MutationAndPerfResult, ServiceResult
from services.graph_service import GraphService
from services.mock_adapter import MockBatchRunner, MockMutationEvaluator, MockTestGenerator

SERVICE = GraphService()


# ---------------------------- core/validation.py ---------------------------- #
def test_validate_non_string_is_empty_error():
    assert validate_source(None).kind == "empty"  # type: ignore[arg-type]


def test_validate_null_byte_does_not_crash():
    assert validate_source("x = 1\x00").kind == "syntax"


def test_safe_run_catches_import_error():
    def boom(_: str):
        raise ImportError("yok")
    res = safe_run("x = 1", boom)
    assert res.error.kind == "dependency"


def test_safe_run_catches_unexpected_error():
    def boom(_: str):
        raise RuntimeError("bozuk")
    res = safe_run("x = 1", boom)
    assert res.error.kind == "unexpected" and "RuntimeError" in res.error.message


def test_safe_run_success():
    assert safe_run("x = 1", len).value == 5


# ------------------------------ graph_service ------------------------------- #
def test_module_level_call_and_repeat_count():
    graph = SERVICE.build_graph("print(1)\nprint(2)\n").value
    assert graph.nodes["module"]["kind"] == "module"
    assert graph["module"]["call:print"]["count"] == 2


def test_async_function_and_async_for():
    code = "async def f(xs):\n    async for x in xs:\n        return x\n"
    graph = SERVICE.build_graph(code).value
    assert graph.has_edge("fn:f", "for:2:4")


def test_dynamic_call_is_skipped_without_crash():
    graph = SERVICE.build_graph("def f(g):\n    return g()()\n").value
    assert not any(n.startswith("call:") and n.endswith("()") for n in graph.nodes)


def test_dot_escapes_quotes():
    dot = SERVICE.to_dot(SERVICE.build_graph('def f():\n    return "a".join([])\n').value)
    assert dot.count("{") == dot.count("}") and "call:" in dot


def test_pyvis_html_output():
    pytest.importorskip("pyvis")
    graph = SERVICE.build_graph("def f(x):\n    return len(x)\n").value
    res = SERVICE.to_pyvis_html(graph)
    assert res.ok and "<html" in res.value.lower()


def test_render_dot_returns_result_not_exception():
    """graphviz/dot kurulu olmasa bile çökmemeli; sonuç ya bayt ya hata nesnesi."""
    res = SERVICE.render_dot("digraph G { a -> b }")
    assert isinstance(res, ServiceResult) and (res.ok or res.error is not None)


def test_pyvis_missing_dependency_is_reported(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("pyvis"):
            raise ImportError("pyvis yok")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    graph = SERVICE.build_graph("def f():\n    return 1\n").value
    assert SERVICE.to_pyvis_html(graph).error.kind == "dependency"


# ------------------------------ config_manager ------------------------------ #
def test_config_lists_and_add_sample():
    cfg = ConfigManager()
    assert "HumanEval" in cfg.dataset_names and len(cfg.datasets) == 4
    cfg.add_sample(CodeSample("X/1", "g", "def g():\n    return 1\n"))
    assert cfg.get_sample("X/1").entry_point == "g"
    assert cfg.get_sample("yok") is None and len(cfg.list_samples()) >= 6


def test_config_reset_creates_fresh_singleton():
    first = ConfigManager()
    ConfigManager.reset()
    second = ConfigManager()
    assert second is not first and second is ConfigManager()
    assert second.get_sample("X/1") is None


# ------------------------------- mock_adapter ------------------------------- #
def test_mock_generator_with_invalid_and_function_free_code():
    gen = MockTestGenerator()
    bad = gen.generate("def (:", "Random")
    assert bad.cover_rate == 0.0 and bad.covered_lines == []
    plain = gen.generate("x = 1\ny = 2\n", "UnknownAlgo")
    assert 0 <= plain.cover_rate <= 100 and "def test_func_1" in plain.generated_test_code


def test_mock_mutation_and_batch_are_deterministic():
    a = MockMutationEvaluator().evaluate("x = 1\n", "t")
    assert a == MockMutationEvaluator().evaluate("x = 1\n", "t")
    first = MockBatchRunner().run("HumanEval")
    second = MockBatchRunner().run("HumanEval")
    assert first.to_dict() == second.to_dict()
    assert first.sample_count == 100


def test_mutation_schema_rejects_inconsistent_counts():
    with pytest.raises(ValueError):
        MutationAndPerfResult(50.0, 9, 5, 1.0, 100.0)
