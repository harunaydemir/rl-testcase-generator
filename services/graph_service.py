"""US1 – Kodun graf gösterimi (Call Graph + kontrol akışı düğümleri)."""
from __future__ import annotations

import ast
import builtins
from typing import Dict, List, Optional

import networkx as nx

from core.validation import safe_run
from models.schemas import AnalysisError, ServiceResult

#: düğüm türü -> (renk, graphviz şekli); tüm çıktı biçimleri tek stil tablosu kullanır.
NODE_STYLE: Dict[str, Dict[str, str]] = {
    "module": {"color": "#9aa0a6", "shape": "box"},
    "function": {"color": "#4f8df5", "shape": "box"},
    "if": {"color": "#f5a623", "shape": "diamond"},
    "for": {"color": "#7ed321", "shape": "hexagon"},
    "while": {"color": "#50c8a0", "shape": "hexagon"},
    "return": {"color": "#d0021b", "shape": "oval"},
    "builtin": {"color": "#b8a1ff", "shape": "ellipse"},
    "external": {"color": "#ff8fb1", "shape": "ellipse"},
}

_CONTROL_KINDS = {
    ast.If: "if", ast.For: "for", ast.AsyncFor: "for",
    ast.While: "while", ast.Return: "return",
}
_MODULE_ID = "module"


def _dotted_name(node: ast.AST) -> Optional[str]:
    """`math.log` gibi nitelikli çağrı adını metne çevirir; çözülemezse None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


class _GraphBuilder(ast.NodeVisitor):
    """AST'yi dolaşıp fonksiyon, kontrol akışı ve çağrı düğümlerini üretir."""

    def __init__(self, defined: set) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._defined = defined
        self._flow: List[str] = []   # kontrol akışı ebeveyn yığını
        self._funcs: List[str] = []  # çağıran fonksiyon yığını

    def _add_edge(self, src: str, dst: str, relation: str) -> None:
        """Kenar ekler; tekrar eden çağrıları `count` ile sayar."""
        if self.graph.has_edge(src, dst):
            self.graph[src][dst]["count"] += 1
        else:
            self.graph.add_edge(src, dst, relation=relation, count=1)

    def _enter(self, node_id: str, kind: str, label: str, line: Optional[int]) -> None:
        """Düğüm oluşturur, ebeveynine bağlar ve yığına iter."""
        self.graph.add_node(node_id, kind=kind, label=label, line=line)
        if self._flow:
            self._add_edge(self._flow[-1], node_id, "flow")
        self._flow.append(node_id)

    def _visit_function(self, node: ast.AST) -> None:
        name = node.name  # type: ignore[attr-defined]
        node_id = f"fn:{name}"
        self._enter(node_id, "function", name, node.lineno)  # type: ignore[attr-defined]
        self._funcs.append(node_id)
        self.generic_visit(node)
        self._funcs.pop()
        self._flow.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def _visit_control(self, node: ast.AST) -> None:
        kind = _CONTROL_KINDS[type(node)]
        self._enter(f"{kind}:{node.lineno}:{node.col_offset}", kind,  # type: ignore[attr-defined]
                    f"{kind} (L{node.lineno})", node.lineno)  # type: ignore[attr-defined]
        self.generic_visit(node)
        self._flow.pop()

    visit_If = visit_For = visit_AsyncFor = visit_While = visit_Return = _visit_control

    def visit_Call(self, node: ast.Call) -> None:
        """Çağrıyı çağıran fonksiyondan çağrılana yönlü kenar olarak ekler."""
        name = _dotted_name(node.func)
        if name:
            if name in self._defined:
                callee, kind = f"fn:{name}", "function"
            elif "." not in name and hasattr(builtins, name):
                callee, kind = f"call:{name}", "builtin"
            else:
                callee, kind = f"call:{name}", "external"
            if callee not in self.graph:
                self.graph.add_node(callee, kind=kind, label=name, line=None)
            caller = self._funcs[-1] if self._funcs else _MODULE_ID
            if caller == _MODULE_ID and caller not in self.graph:
                self.graph.add_node(_MODULE_ID, kind="module", label="<module>", line=None)
            self._add_edge(caller, callee, "call")
        self.generic_visit(node)


class GraphService:
    """Python kaynak kodundan yönlü graf (DiGraph) üretir ve görselleştirir."""

    def build_graph(self, source: str) -> ServiceResult[nx.DiGraph]:
        """Kaynak kodu analiz eder; SyntaxError'da çökmek yerine hata nesnesi döndürür."""
        return safe_run(source, self._build)

    @staticmethod
    def _build(source: str) -> nx.DiGraph:
        tree = ast.parse(source)
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        builder = _GraphBuilder(defined)
        builder.visit(tree)
        return builder.graph

    @staticmethod
    def summary(graph: nx.DiGraph) -> Dict[str, int]:
        """Düğüm türüne göre sayım + kenar sayısı."""
        counts: Dict[str, int] = {}
        for _, data in graph.nodes(data=True):
            counts[data["kind"]] = counts.get(data["kind"], 0) + 1
        counts["edges"] = graph.number_of_edges()
        return counts

    # ------------------------------------------------------------------ #
    # Çıktı biçimleri
    # ------------------------------------------------------------------ #
    @staticmethod
    def to_pyvis_html(graph: nx.DiGraph, height: str = "600px") -> ServiceResult[str]:
        """İnteraktif HTML graf (pyvis)."""
        def render(_: str) -> str:
            from pyvis.network import Network
            net = Network(height=height, width="100%", directed=True, cdn_resources="in_line")
            for node_id, d in graph.nodes(data=True):
                net.add_node(node_id, label=d["label"], title=f"{d['kind']}",
                             color=NODE_STYLE[d["kind"]]["color"])
            for src, dst, d in graph.edges(data=True):
                net.add_edge(src, dst, title=d["relation"], dashes=d["relation"] == "flow")
            return net.generate_html()
        return safe_run("pass", render)

    @staticmethod
    def to_dot(graph: nx.DiGraph) -> str:
        """Graphviz DOT metni (`st.graphviz_chart` doğrudan çizer)."""
        def esc(text: str) -> str:
            return text.replace("\\", "\\\\").replace('"', '\\"')
        lines = ["digraph G {", "  rankdir=LR;", '  node [style=filled, fontname="Helvetica"];']
        for node_id, d in graph.nodes(data=True):
            st = NODE_STYLE[d["kind"]]
            lines.append(f'  "{esc(node_id)}" [label="{esc(d["label"])}", '
                         f'shape={st["shape"]}, fillcolor="{st["color"]}"];')
        for src, dst, d in graph.edges(data=True):
            style = "dashed" if d["relation"] == "flow" else "solid"
            lines.append(f'  "{esc(src)}" -> "{esc(dst)}" [style={style}];')
        lines.append("}")
        return "\n".join(lines)

    @staticmethod
    def render_dot(dot: str, fmt: str = "png") -> ServiceResult[bytes]:
        """DOT'u `graphviz` paketiyle ikili görüntüye çevirir (sistemde dot gerekir)."""
        def render(_: str) -> bytes:
            import graphviz
            return graphviz.Source(dot).pipe(format=fmt)
        return safe_run("pass", render)

    @staticmethod
    def to_matplotlib(graph: nx.DiGraph):  # -> matplotlib.figure.Figure
        """Matplotlib şekli döndürür (global pyplot durumu kullanmaz)."""
        from matplotlib.figure import Figure
        fig = Figure(figsize=(9, 6))
        ax = fig.add_subplot(111)
        pos = nx.spring_layout(graph, seed=7, k=1.2)
        colors = [NODE_STYLE[d["kind"]]["color"] for _, d in graph.nodes(data=True)]
        labels = {n: d["label"] for n, d in graph.nodes(data=True)}
        nx.draw_networkx(graph, pos, ax=ax, labels=labels, node_color=colors,
                         node_size=1400, font_size=8, arrows=True, arrowsize=14)
        ax.set_axis_off()
        return fig
