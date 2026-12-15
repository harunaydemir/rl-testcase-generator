"""Hedef fonksiyonların bulunması ve eylemlere (stratejilere) göre girdi üretimi."""
from __future__ import annotations

import ast
import random
import string
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

Spec = Tuple[Any, ...]

#: RL eylemleri: her eylem bir girdi üretme stratejisidir.
STRATEGIES: Tuple[str, ...] = (
    "empty", "single", "small", "negative", "large",
    "sorted", "repeated", "mixed", "constants", "mutate",
)
KINDS: Tuple[str, ...] = ("int", "float", "bool", "str", "list", "dict", "tuple", "any")

_ANY: Spec = ("any",)
_GUESSES: Tuple[Spec, ...] = (
    ("int",), ("str",), ("list", ("int",)), ("list", ("str",)),
    ("dict", ("str",), ("int",)), ("float",), ("bool",),
)
_LIST_NAMES = {"list", "sequence", "iterable", "collection", "set", "frozenset", "iterator"}
_STR_METHODS = {"lower", "upper", "split", "strip", "startswith", "endswith", "replace",
                "isdigit", "isalpha", "encode", "join", "swapcase", "splitlines", "lstrip", "rstrip"}
_DICT_METHODS = {"keys", "values", "items", "get", "setdefault"}
_LIST_METHODS = {"append", "extend", "sort", "insert"}
_MIXED_CHARS = string.ascii_letters + string.digits + " ()[]{}<>.,!?-_+*/"


@dataclass(frozen=True)
class Target:
    """Test edilecek bir fonksiyon veya parametresiz kurulabilen sınıfın metodu."""

    name: str
    expr: str
    params: Tuple[Spec, ...]
    required: int
    lines: FrozenSet[int]
    is_generator: bool = False
    owner: Optional[str] = None

    def call(self, args: Sequence[Any]) -> str:
        """Çağrının Python kaynak karşılığı."""
        text = f"{self.expr}({', '.join(map(repr, args))})"
        return f"list({text})" if self.is_generator else text


def parse_type(node: Optional[ast.AST]) -> Spec:
    """Tip açıklamasını basit bir tip tanımına çevirir."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return parse_type(ast.parse(node.value, mode="eval").body)
        except SyntaxError:
            return _ANY
    if isinstance(node, ast.BinOp):
        left = parse_type(node.left)
        return left if left != _ANY else parse_type(node.right)
    if isinstance(node, ast.Subscript):
        return _parse_generic(node)
    name = getattr(node, "id", getattr(node, "attr", "")).lower()
    if name in _LIST_NAMES:
        return ("list", ("int",))
    if name == "dict":
        return ("dict", ("str",), ("int",))
    if name == "tuple":
        return ("tuple", ("int",), ("int",))
    return (name,) if name in ("int", "float", "bool", "str") else _ANY


def _parse_generic(node: ast.Subscript) -> Spec:
    name = getattr(node.value, "id", getattr(node.value, "attr", "")).lower()
    inner = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    args = [parse_type(item) for item in inner]
    if name in _LIST_NAMES:
        return ("list", args[0] if args[0] != _ANY else ("int",))
    if name in ("dict", "mapping") and len(args) == 2:
        return ("dict", *args)
    if name == "tuple":
        return ("tuple", *[a for a in args if a != _ANY])
    if name in ("optional", "union"):
        return next((a for a in args if a != _ANY), _ANY)
    return _ANY


def type_of(value: Any) -> Spec:
    """Örnek bir değerden tip tanımı çıkarır."""
    if isinstance(value, (list, set)):
        items = list(value)
        return ("list", type_of(items[0]) if items else ("int",))
    if isinstance(value, dict):
        key, val = next(iter(value.items()), ("a", 1))
        return ("dict", type_of(key), type_of(val))
    if isinstance(value, tuple):
        return ("tuple", *map(type_of, value))
    name = type(value).__name__
    return (name,) if name in KINDS else _ANY


def _example_types(func: ast.FunctionDef) -> List[Spec]:
    """Docstring'deki `ad(...)` örnek çağrılarından parametre tiplerini okur."""
    doc = ast.get_docstring(func) or ""
    start = doc.find(func.name + "(")
    while start >= 0:
        end = doc.find(")", start)
        while 0 <= end <= start + 300:
            try:
                call = ast.parse(doc[start:end + 1], mode="eval").body
                if isinstance(call, ast.Call) and call.args:
                    return [type_of(ast.literal_eval(a)) for a in call.args]
                break
            except (SyntaxError, ValueError, TypeError):
                end = doc.find(")", end + 1)
        start = doc.find(func.name + "(", start + 1)
    return []


def _usage_type(func: ast.FunctionDef, name: str) -> Spec:
    """Parametrenin gövdedeki kullanımından tipini tahmin eder."""
    def is_param(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == name

    for node in ast.walk(func):
        if isinstance(node, ast.Attribute) and is_param(node.value):
            if node.attr in _STR_METHODS:
                return ("str",)
            if node.attr in _DICT_METHODS:
                return ("dict", ("str",), ("int",))
            if node.attr in _LIST_METHODS:
                return ("list", ("int",))
        if isinstance(node, ast.BinOp) and is_param(node.left) and isinstance(
                node.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Pow)):
            return ("int",)
        if isinstance(node, ast.Compare) and is_param(node.left) and any(
                isinstance(c, ast.Constant) and type(c.value) is int for c in node.comparators):
            return ("int",)
        if isinstance(node, (ast.For, ast.comprehension)) and is_param(node.iter):
            return ("list", ("int",))
    return _ANY


def _is_generator(func: ast.FunctionDef) -> bool:
    stack: List[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
    return False


def _make_target(func: ast.FunctionDef, owner: Optional[str] = None) -> Optional[Target]:
    decorators = {getattr(d, "id", getattr(d, "attr", "")) for d in func.decorator_list}
    if func.args.kwonlyargs and None in func.args.kw_defaults:
        return None
    if decorators & {"property", "cached_property", "setter", "contextmanager"}:
        return None
    args = [*func.args.posonlyargs, *func.args.args]
    if owner and "staticmethod" not in decorators:
        args = args[1:]
    examples = _example_types(func)
    specs = []
    for index, arg in enumerate(args):
        spec = parse_type(arg.annotation)
        if spec == _ANY and len(examples) == len(args):
            spec = examples[index]
        specs.append(spec if spec != _ANY else _usage_type(func, arg.arg))
    required = max(0, len(args) - len(func.args.defaults))
    lines = frozenset(range(func.body[0].lineno, (func.end_lineno or func.lineno) + 1))
    expr = f"{owner}().{func.name}" if owner else func.name
    name = f"{owner}_{func.name}" if owner else func.name
    return Target(name, expr, tuple(specs), required, lines, _is_generator(func), owner)


def find_targets(source: str) -> List[Target]:
    """Modül düzeyindeki fonksiyonları ve sınıf metodlarını hedef olarak listeler."""
    found: List[Optional[Target]] = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            found.append(_make_target(node))
        elif isinstance(node, ast.ClassDef):
            found.extend(_make_target(item, node.name) for item in node.body
                         if isinstance(item, ast.FunctionDef) and not item.name.startswith("__"))
    unique = {t.expr: t for t in found if t and not t.name.startswith("test")}
    return list(unique.values())


def find_constants(source: str) -> Dict[str, List[Any]]:
    """Kodda geçen sayı ve metin sabitlerini (docstring hariç) toplar."""
    tree = ast.parse(source)
    skip = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    values = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in skip]
    numbers = {v for v in values if type(v) in (int, float) and abs(v) < 10_000}
    texts = {v for v in values if isinstance(v, str) and len(v) <= 40}
    return {"number": sorted(numbers), "text": sorted(texts)}


class InputGenerator:
    """Seçilen stratejiye göre hedef fonksiyon için argüman listesi üretir."""

    def __init__(self, constants: Dict[str, List[Any]], rng: random.Random) -> None:
        self.constants = constants
        self.rng = rng

    def arguments(self, target: Target, strategy: str, seeds: Sequence[List[Any]]) -> List[Any]:
        """`seeds`: bu hedefte daha önce coverage kazandıran argümanlar."""
        if strategy == "mutate":
            usable = [seed for seed in seeds if seed]
            if usable:
                args = list(self.rng.choice(usable[-3:]))
                index = self.rng.randrange(len(args))
                args[index] = self._mutate(args[index])
                return args
            strategy = "small"
        count = self.rng.randint(target.required, len(target.params))
        return [self.value(spec, strategy if i == 0 or self.rng.random() < 0.7 else "small")
                for i, spec in enumerate(target.params[:count])]

    def value(self, spec: Spec, strategy: str) -> Any:
        """Tek bir tip için değer üretir."""
        kind = spec[0]
        if kind == "any":
            return self.value(self.rng.choice(_GUESSES), strategy)
        if kind == "bool":
            return self.rng.random() < 0.5
        if kind in ("int", "float"):
            return self._number(kind, strategy)
        if kind == "str":
            return self._text(strategy)
        if kind == "tuple":
            return tuple(self.value(s, strategy) for s in spec[1:])
        size = {"empty": 0, "single": 1}.get(strategy, self.rng.randint(2, 6))
        if kind == "dict":
            return {self._hashable(self.value(spec[1], strategy)): self.value(spec[2], strategy)
                    for _ in range(size)}
        return self._list(spec[1], strategy, size)

    def _list(self, item: Spec, strategy: str, size: int) -> List[Any]:
        if item[0] == "any":
            item = self.rng.choice(_GUESSES[:2])
        inner = "small" if strategy in ("single", "sorted") else strategy
        if strategy == "repeated":
            half = [self.value(item, "small") for _ in range(self.rng.randint(1, 3))]
            return half + half[::-1]
        items = [self.value(item, inner) for _ in range(size)]
        if strategy == "sorted":
            items.sort(key=lambda v: (str(type(v)), v if isinstance(v, (int, float, str)) else repr(v)))
        return items

    def _number(self, kind: str, strategy: str) -> Any:
        rng = self.rng
        ranges = {"empty": (0, 0), "single": (1, 1), "negative": (-20, -1),
                  "large": (50, 1000), "mixed": (-100, 100)}
        if strategy == "constants" and self.constants["number"]:
            number = rng.choice(self.constants["number"]) + rng.choice((-1, 0, 0, 1))
        else:
            number = rng.randint(*ranges.get(strategy, (0, 12)))
        if kind == "int":
            return int(number)
        fraction = rng.choice((0.0, 0.25, 0.5)) if strategy not in ("empty", "single") else 0.0
        return float(number) + fraction

    def _text(self, strategy: str) -> str:
        rng = self.rng

        def word(size: int, chars: str = string.ascii_lowercase) -> str:
            return "".join(rng.choice(chars) for _ in range(size))

        if strategy == "empty":
            return ""
        if strategy == "single":
            return word(1, string.ascii_letters + string.digits)
        if strategy == "negative":
            return word(rng.randint(2, 6), string.ascii_uppercase)
        if strategy == "large":
            return " ".join(word(rng.randint(1, 7)) for _ in range(rng.randint(3, 8)))
        if strategy == "sorted":
            return "".join(sorted(word(rng.randint(3, 7))))
        if strategy == "repeated":
            half = word(rng.randint(1, 3))
            return half + half[::-1]
        if strategy == "mixed":
            return word(rng.randint(3, 12), _MIXED_CHARS)
        if strategy == "constants" and self.constants["text"]:
            return "".join(rng.choice(self.constants["text"]) for _ in range(rng.randint(1, 4)))
        return word(rng.randint(2, 6))

    def _hashable(self, value: Any) -> Any:
        return value if isinstance(value, (int, float, str, bool, tuple)) else str(value)

    def _mutate(self, value: Any) -> Any:
        rng = self.rng
        if isinstance(value, bool):
            return not value
        if isinstance(value, (int, float)):
            return rng.choice((value + 1, value - 1, value * 2, -value, value + 10))
        if isinstance(value, str):
            return "".join(map(str, self._mutate_items(list(value), rng.choice(_MIXED_CHARS))))
        if isinstance(value, list):
            return self._mutate_items(list(value), None)
        if isinstance(value, tuple) and value:
            index = rng.randrange(len(value))
            return value[:index] + (self._mutate(value[index]),) + value[index + 1:]
        if isinstance(value, dict) and value:
            key = rng.choice(list(value))
            return {**value, key: self._mutate(value[key])}
        return value

    def _mutate_items(self, items: List[Any], extra: Any) -> List[Any]:
        if not items:
            return [extra if extra is not None else self.rng.randint(0, 10)]
        index = self.rng.randrange(len(items))
        action = self.rng.choice(("drop", "copy", "swap", "change"))
        if action == "drop":
            del items[index]
        elif action == "copy":
            items.insert(index, items[index])
        elif action == "swap":
            items.reverse()
        else:
            items[index] = extra if extra is not None else self._mutate(items[index])
        return items
