"""US5 – Mutation score, test çalışma süresi ve derlenme (compilation) oranı.

Kaynak koddaki operatörler tek tek değiştirilerek "mutant"lar üretilir
(ör. + yerine -). Testler hem orijinal kodda hem mutantta çalıştırılır;
davranış (test sonucu veya fonksiyon dönüş değeri) değişirse mutant "öldürülmüş"
sayılır. Böylece assert içermeyen testler de değerlendirilebilir.

Testler fonksiyonları doğrudan adıyla çağırmalıdır (import etmeden).
Uyarı: kod ayrı bir süreçte çalışır ama güvenlik kum havuzu (sandbox) değildir.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from typing import List, Optional, Tuple

from models.schemas import MutationAndPerfResult
from services.interfaces import MutationBackend

#: operatör -> yerine konacak operatör
_SWAPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult,
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.And: ast.Or, ast.Or: ast.And,
}

# Alt süreçte çalışan koşucu: stdin'den JSON alır, stdout'a JSON yazar.
_RUNNER = r'''
import contextlib, functools, io, json, re, sys, time

data = json.load(sys.stdin)
calls, depth = [], [0]

def show(value):
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))[:500]

def record(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        depth[0] += 1
        try:
            result = func(*args, **kwargs)
        finally:
            depth[0] -= 1
        if depth[0] == 0:
            calls.append(show(result))
        return result
    return wrapper

outcomes, elapsed = [], 0.0
with contextlib.redirect_stdout(io.StringIO()):
    space = {"__name__": "solution"}
    exec(data["source"], space)
    for name, obj in list(space.items()):
        if callable(obj) and getattr(obj, "__module__", None) == "solution" and not isinstance(obj, type):
            space[name] = record(obj)
    for chunk in data["tests"]:
        calls.clear()
        start = time.perf_counter()
        try:
            local = dict(space)
            exec(chunk, local)
            for name, obj in list(local.items()):
                if name.startswith("test") and name not in space and callable(obj):
                    obj()
            status = "pass"
        except Exception as exc:
            status = type(exc).__name__
        elapsed += time.perf_counter() - start
        outcomes.append([status, list(calls)])
json.dump({"outcomes": outcomes, "ms": elapsed * 1000}, sys.stdout)
'''


class _Mutator(ast.NodeTransformer):
    """Ağaçtaki yalnızca `target` sıradaki mutasyon noktasını değiştirir."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0

    def _hit(self) -> bool:
        hit = self.count == self.target
        self.count += 1
        return hit

    def _swap(self, op):
        new = _SWAPS.get(type(op))
        return new() if new and self._hit() else op

    def visit_BinOp(self, node):
        self.generic_visit(node)
        node.op = self._swap(node.op)
        return node

    visit_AugAssign = visit_BoolOp = visit_BinOp

    def visit_Compare(self, node):
        self.generic_visit(node)
        node.ops = [self._swap(op) for op in node.ops]
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            return ast.Constant(not node.value) if self._hit() else node
        if isinstance(node.value, int):
            return ast.Constant(node.value + 1) if self._hit() else node
        return node

    def visit_arg(self, node):
        return node  # tip açıklamaları mutasyona uğratılmaz

    def visit_FunctionDef(self, node):
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def generate_mutants(source: str, limit: Optional[int] = None) -> List[str]:
    """Her biri tek değişiklik içeren mutant kodları döndürür."""
    counter = _Mutator(target=-1)
    counter.visit(ast.parse(source))
    total = counter.count if limit is None else min(counter.count, limit)
    return [ast.unparse(_Mutator(i).visit(ast.parse(source))) for i in range(total)]


def _compiles(code: str) -> bool:
    try:
        compile(code, "<test>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def split_tests(test_code: str) -> List[str]:
    """Test kodunu her biri tek test fonksiyonu içeren parçalara böler.

    İlk testten önceki satırlar (import, yardımcılar) her parçaya eklenir.
    Böylece tek bir bozuk test diğerlerini etkilemez.
    """
    header: List[str] = []
    chunks: List[List[str]] = []
    decorators: List[str] = []
    for line in test_code.splitlines():
        if line.startswith("@"):
            decorators.append(line)
        elif line.startswith(("def test", "async def test")):
            chunks.append(decorators + [line])
            decorators = []
        elif chunks:
            chunks[-1].append(line)
        else:
            header.append(line)
    if not chunks:
        return [test_code] if test_code.strip() else []
    return ["\n".join(header + chunk) for chunk in chunks]


class MutationEvaluator(MutationBackend):
    """US5 gerçek uygulaması."""

    def __init__(self, timeout_s: float = 3.0, max_mutants: int = 50) -> None:
        self.timeout_s = timeout_s
        self.max_mutants = max_mutants

    def _run(self, source: str, tests: List[str]) -> Optional[Tuple[list, float]]:
        """Testleri alt süreçte çalıştırır; zaman aşımı/çökme durumunda None."""
        env = dict(os.environ, PYTHONHASHSEED="0")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RUNNER],
                input=json.dumps({"source": source, "tests": tests}),
                capture_output=True, text=True, timeout=self.timeout_s, env=env, check=True,
            )
            data = json.loads(proc.stdout)
        except (subprocess.SubprocessError, ValueError):
            return None
        return data["outcomes"], data["ms"]

    def evaluate(self, source_code: str, test_code: str) -> MutationAndPerfResult:
        """Mutation score, süre (ms) ve derlenme oranını döndürür; hata fırlatmaz."""
        chunks = split_tests(test_code)
        tests = [c for c in chunks if _compiles(c)]
        rate = round(100 * len(tests) / len(chunks), 2) if chunks else 0.0

        baseline = self._run(source_code, tests) if tests and _compiles(source_code) else None
        if baseline is None:
            return MutationAndPerfResult(0.0, 0, 0, 0.0, rate)

        expected, elapsed_ms = baseline
        mutants = generate_mutants(source_code, self.max_mutants)
        killed = 0
        for mutant in mutants:
            result = self._run(mutant, tests)
            if result is None or result[0] != expected:
                killed += 1
        score = round(100 * killed / len(mutants), 2) if mutants else 0.0
        return MutationAndPerfResult(score, killed, len(mutants), round(elapsed_ms, 3), rate)
