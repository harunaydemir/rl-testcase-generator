"""WB-03 (US1): GraphService / _GraphBuilder.visit_Call ve _add_edge için beyaz kutu testi."""
from services.graph_service import GraphService

CODE = (
    "import math\n"
    "def helper():\n"
    "    return 1\n"
    "def f(fs):\n"
    "    fs[0]()\n"        # D1 yanlış: çağrılan ad çözülemez (dinamik çağrı), atlanır
    "    helper()\n"       # D2 doğru: kodda tanımlı fonksiyon
    "    helper()\n"       # D4 yanlış + _add_edge tekrar kolu: count artar
    "    len(fs)\n"        # D3 doğru: yerleşik fonksiyon
    "    math.log(2)\n"    # D3 yanlış: noktalı (harici) ad
    "    unknown()\n"      # D3 yanlış: noktasız ama yerleşik değil (harici)
    "print(1)\n"           # D5 yanlış, D6 doğru: modül düzeyinde ilk çağrı, <module> düğümü eklenir
    "print(2)\n"           # D6 yanlış: <module> zaten var, kenar sayacı artar
)


def test_wb03_visit_call_all_branches():
    """visit_Call içindeki tüm karar dalları ve _add_edge'in iki kolu en az bir kez çalışır."""
    graph = GraphService().build_graph(CODE).value
    kinds = {n: d["kind"] for n, d in graph.nodes(data=True)}

    # D2 / D3 / D3-else: düğüm türleri
    assert kinds["fn:helper"] == "function"
    assert kinds["call:len"] == "builtin" and kinds["call:print"] == "builtin"
    assert kinds["call:math.log"] == "external" and kinds["call:unknown"] == "external"

    # D1: dinamik çağrı (fs[0]()) için düğüm veya kenar üretilmez
    calls = {v for _, v, d in graph.out_edges("fn:f", data=True) if d["relation"] == "call"}
    assert calls == {"fn:helper", "call:len", "call:math.log", "call:unknown"}

    # _add_edge: ilk ekleme count=1, tekrar eden çağrıda count artar
    assert graph["fn:f"]["call:len"]["count"] == 1
    assert graph["fn:f"]["fn:helper"]["count"] == 2

    # D5 / D6: modül düzeyindeki çağrılar <module> düğümüne bağlanır
    module = [n for n, k in kinds.items() if k == "module"]
    assert len(module) == 1 and graph[module[0]]["call:print"]["count"] == 2
