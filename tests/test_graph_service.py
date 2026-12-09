"""White-box testler: GraphService (US1)."""
import pytest

from services.graph_service import GraphService

CODE = """
import math
def helper(x):
    return math.log(x)

def f(items):
    total = 0
    for i in range(len(items)):
        if items[i] > 0:
            total += helper(items[i])
    while total > 100:
        total -= 1
    return total
"""


@pytest.fixture
def graph():
    res = GraphService().build_graph(CODE)
    assert res.ok
    return res.value


def test_call_graph_edges(graph):
    """Fonksiyon -> yerleşik/harici/dahili çağrı kenarları doğru kurulmalı."""
    assert graph.has_edge("fn:f", "call:range")
    assert graph.has_edge("fn:f", "call:len")
    assert graph.has_edge("fn:helper", "call:math.log")
    assert graph.has_edge("fn:f", "fn:helper")
    assert graph.nodes["call:range"]["kind"] == "builtin"
    assert graph.nodes["call:math.log"]["kind"] == "external"


def test_control_flow_nodes(graph):
    """if/for/while/return düğümleri üretilmeli."""
    kinds = GraphService.summary(graph)
    assert kinds["for"] == 1 and kinds["if"] == 1 and kinds["while"] == 1
    assert kinds["return"] == 2


def test_syntax_error_returns_error_object():
    """Geçersiz kod programı çökertmemeli."""
    res = GraphService().build_graph("def broken(:\n    pass")
    assert not res.ok and res.error.kind == "syntax" and res.error.lineno == 1


def test_empty_source():
    assert GraphService().build_graph("  ").error.kind == "empty"


def test_dot_output_contains_nodes(graph):
    dot = GraphService.to_dot(graph)
    assert dot.startswith("digraph") and '"fn:f" -> "call:range"' in dot


def test_matplotlib_figure(graph):
    assert GraphService.to_matplotlib(graph) is not None
