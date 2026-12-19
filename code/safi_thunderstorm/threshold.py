"""Threshold formulas: the ThunderSTORM FormulaParser subset for thresholds.

Threshold formulas are arithmetic over filter planes, e.g. ``std(Wave.F1)``
or ``6*std(Wave.F1) + mean(Wave.F2)``. The Java grammar allows logic
operators too, but rejects them in threshold mode; this parser accepts the
threshold subset: numbers, ``+ - * /`` with the usual precedence, unary minus,
parentheses, the eight built-in statistics functions, and ``Filter.Plane``
variable references. Statistics follow ImageJ semantics: population standard
deviation, and the median of an even count is the mean of the middle pair.
"""
from __future__ import annotations

import numpy as np

FUNCTIONS = ("var", "std", "mean", "median", "max", "min", "sum", "abs")


class FormulaError(ValueError):
    pass


def _tokenize(formula):
    tokens, i, n = [], 0, len(formula)
    while i < n:
        ch = formula[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit() or (ch == "." and i + 1 < n
                              and formula[i + 1].isdigit()):
            j = i
            while j < n and (formula[j].isdigit() or formula[j] == "."):
                j += 1
            tokens.append(("num", formula[i:j]))
            i = j
        elif ch.isalpha() or ch == "_":
            j = i
            while j < n and (formula[j].isalnum() or formula[j] == "_"):
                j += 1
            tokens.append(("name", formula[i:j]))
            i = j
        elif ch in "+-*/(),.":
            tokens.append((ch, ch))
            i += 1
        else:
            raise FormulaError(f"阈值公式含有无法识别的字符 {ch!r}: {formula!r}")
    return tokens


class _Parser:
    def __init__(self, tokens, formula):
        self.tokens, self.pos, self.formula = tokens, 0, formula

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def next(self):
        token = self.peek()
        self.pos += 1
        return token

    def expect(self, kind):
        token = self.next()
        if token[0] != kind:
            raise FormulaError(f"阈值公式语法错误：期望 {kind!r}，得到 {token[1]!r}"
                               f"（{self.formula!r}）")
        return token

    def parse(self):
        tree = self.expr()
        if self.pos != len(self.tokens):
            raise FormulaError(f"阈值公式有多余内容：{self.formula!r}")
        return tree

    def expr(self):
        node = self.term()
        while self.peek()[0] in ("+", "-"):
            op = self.next()[0]
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek()[0] in ("*", "/"):
            op = self.next()[0]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek()[0] == "-":
            self.next()
            return ("neg", self.unary())
        if self.peek()[0] == "+":
            self.next()
            return self.unary()
        return self.atom()

    def atom(self):
        kind, text = self.peek()
        if kind == "num":
            self.next()
            return ("num", float(text))
        if kind == "(":
            self.next()
            node = self.expr()
            self.expect(")")
            return node
        if kind == "name":
            self.next()
            if self.peek()[0] == "(":
                self.next()
                arg = self.expr()
                self.expect(")")
                if text.lower() not in FUNCTIONS:
                    raise FormulaError(f"阈值公式里的函数 {text!r} 不存在"
                                       f"（支持：{', '.join(FUNCTIONS)}）")
                return ("fn", text.lower(), arg)
            if self.peek()[0] == ".":
                self.next()
                _kind, plane = self.next()
                if _kind != "name":
                    raise FormulaError(f"变量名格式错误（应为 滤波名.平面名）: "
                                       f"{self.formula!r}")
                return ("var", text, plane)
            raise FormulaError(f"裸标识符 {text!r} 不是变量或函数: {self.formula!r}")
        raise FormulaError(f"阈值公式语法错误于 {text!r}: {self.formula!r}")


def _stats(name, value):
    arr = np.asarray(value, float)
    if arr.ndim == 0:
        return float(arr)
    if name == "std":
        return float(arr.std())                    # population, like ImageJ
    if name == "var":
        return float(arr.var())
    if name == "mean":
        return float(arr.mean())
    if name == "median":
        return float(np.median(arr))
    if name == "max":
        return float(arr.max())
    if name == "min":
        return float(arr.min())
    if name == "sum":
        return float(arr.sum())
    raise FormulaError(name)


class ThresholdFormula:
    """A parsed threshold formula, evaluated against exported filter planes."""

    def __init__(self, formula):
        self.formula = str(formula)
        self.tree = _Parser(_tokenize(self.formula), self.formula).parse()

    def evaluate(self, planes):
        """``planes`` maps filter variable names to exported plane dicts."""
        return float(self._eval(self.tree, planes))

    def evaluate_tiled(self, planes, seg_sz):
        """The same formula per ``seg_sz`` tile, as a threshold **map**.

        SAFI extension (the plugin's threshold is one global number): the
        statistic is computed within each tile, so a field whose noise varies
        across the view gets a locally adapted threshold the way MATLAB's
        per-tile mean+k*std does. Every referenced 2-D plane is cropped to
        the tile before evaluation.
        """
        rows, cols = int(seg_sz[0]), int(seg_sz[1])
        if rows < 1 or cols < 1:
            raise ValueError("分块尺寸必须是正整数对")
        shape = None
        for exports in (planes or {}).values():
            if not isinstance(exports, dict):
                continue
            for value in exports.values():
                arr = np.asarray(value, float)
                if arr.ndim == 2:
                    shape = arr.shape
                    break
            if shape is not None:
                break
        if shape is None:
            raise FormulaError("没有可分块的二维平面")
        height, width = shape
        out = np.empty((height, width), float)
        for r0 in range(0, height, rows):
            for c0 in range(0, width, cols):
                r1, c1 = min(r0 + rows, height), min(c0 + cols, width)
                tile = {
                    name: {key: (np.asarray(value)[r0:r1, c0:c1]
                                 if np.asarray(value).ndim == 2 else value)
                           for key, value in exports.items()}
                    for name, exports in (planes or {}).items()
                    if isinstance(exports, dict)}
                out[r0:r1, c0:c1] = self.evaluate(tile)
        return out

    def _eval(self, node, planes):
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "neg":
            return -self._eval(node[1], planes)
        if kind == "bin":
            left = self._eval(node[2], planes)
            right = self._eval(node[3], planes)
            op = node[1]
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if right == 0 or (hasattr(right, "__len__") and not np.all(right)):
                raise FormulaError("阈值公式除以零")
            return left / right
        if kind == "fn":
            name, arg = node[1], self._eval(node[2], planes)
            if name == "abs":
                return np.abs(arg)
            return _stats(name, arg)
        if kind == "var":
            _kind, obj, var = node
            exports = (planes or {}).get(obj)
            if not isinstance(exports, dict) or var not in exports:
                known = {k: sorted(v) if isinstance(v, dict) else "?"
                         for k, v in (planes or {}).items()}
                raise FormulaError(
                    f"阈值公式引用了未导出的变量 {obj}.{var}；可用：{known}")
            return np.asarray(exports[var], float)
        raise FormulaError(f"未知的公式节点 {kind!r}")
