"""Seeded generator of semantically valid GQL queries over data/fuzz.gql.

A query starts from a skeleton that binds variables, and its expressions only use bound variables,
property keys that exist and argument types that fit, so the semantic check lets them through and
they reach the planner and the executor. Literals include the edge values that broke the server:
zero, negative numbers, the 56-bit limit, empty and padded strings, non-ASCII text and long strings.

A seed draws its classic query first. With SHAPE_SHARE probability it then draws a query of one of
SHAPES instead: a SELECT, which the server refuses; list literals and IN lists of the sizes where
list storage broke; COLLECT over enough rows; sorts with several keys, one of them repeated with the
other direction; and sorts and DISTINCT rows wide enough to be refused. The shape draw comes after
the classic draws, so a seed that does not draw a shape keeps the classic query it had before the
shapes were added.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from catalog import FORMS, NOT_SUPPORTED_QUERIES, SELECT_QUERIES, Form

FITS = {"int": {"int", "num", "any"}, "num": {"num", "any"}, "str": {"str", "any"}, "bool": {"bool", "any"}, "any": {"any"}}
LITERALS = {
    "int": ["0", "1", "-1", "2", "7", "100", "-100", "72057594037927935", "-72057594037927935",
            # Wider than the 56 bits of a stored integer: these literals have no value.
            "72057594037927936", "9223372036854775807", "9223372036854775808",
            "-9223372036854775808", "18446744073709551615", "18446744073709551616"],
    "num": ["0.5", "-2.25", "1000000.5", "0.0"],
    "str": ["''", "'a'", "'x'", "'  pad  '", "'xxaxx'", "'Ñuñoa'", "'" + "z" * 300 + "'", "'ab,cd'"],
    "bool": ["true", "false", "UNKNOWN"],
    "any": ["NULL"],
}
PROPERTIES = {"i": "int", "f": "num", "s": "str", "b": "bool", "n": "int"}
LABELS = ["A", "B", "C"]
NUMERIC_KEYS = ["i", "f", "n"]
# Three path patterns with no join between them: the rows are the product of the three node sets
# (5 A nodes and 11 nodes in data/fuzz.gql, so 605 or 1331 rows).
COLLECT_PATTERNS = ["(a:A), (b), (c)", "(a), (b), (c)"]

# Chance that a seed draws its query from SHAPES, and the shapes.
SHAPE_SHARE = 0.25
SHAPES = ("select", "long_list", "in_list", "nested_list", "collect", "order_by", "wide_sort", "wide_distinct")
# Sizes of list literals and IN lists: the bands around 33 and 256 elements, where the storage of a
# list broke, and the thousands.
LIST_BANDS = ((31, 34), (255, 258), (1000, 5000))
NESTED_SIZES = (1, 2, 31, 32, 33, 34, 255, 256, 257, 258)
# Numbers of values in a wide sort's row, on both sides of the limit of one row.
WIDE_TARGETS = (1, 2, 10, 100, 509, 510, 511, 512, 513, 600, 1024)
# The most values one row of a sort holds: a page of 4096 bytes keeps its rows and their count, a
# value is 8 bytes and a row never spans two pages, so (4096 - 8) / 8 values fit.
MAX_SORT_VALUES = 511
# Numbers of columns of a wide DISTINCT, on both sides of the limit of one row.
WIDE_DISTINCT_TARGETS = (1, 2, 10, 100, 508, 509, 510, 511, 512, 600, 1024)
# The most values one DISTINCT row holds: the distinct hash keeps its rows in buckets of one page of
# 4096 bytes, with an 8-byte hash per row and 9 bytes for the row count and depth, and a row never
# spans two buckets, so (4096 - 9 - 8) / 8 values fit.
MAX_DISTINCT_VALUES = 509


@dataclass
class Node:
    text: str
    children: list["Node"] = field(default_factory=list)
    type: str = "any"
    reads_data: bool = False
    aggregate: bool = False

    def to_gql(self) -> str:
        if not self.children:
            return self.text
        return self.text.format(*(wrap(c) for c in self.children))

    def is_constant(self) -> bool:
        return not self.reads_data and not self.aggregate and all(c.is_constant() for c in self.children)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


def wrap(node: Node) -> str:
    text = node.to_gql()
    if node.type == "list":
        # A list brackets its own elements, so it is never parenthesized.
        return text
    return f"({text})" if node.children else text


def list_node(elements: list[Node]) -> Node:
    """A list literal whose elements are constants: literals, or lists of them."""
    return Node("[" + ", ".join(f"{{{i}}}" for i in range(len(elements))) + "]", elements, type="list")


def sort_row_values(keys: list[str], returned: list[str]) -> int:
    """The values a sort's row holds: its distinct order keys and the distinct returned values. A key
    that repeats, or a returned value that is also a key, is one value."""
    return len(set(keys) | set(returned))


@dataclass
class GenQuery:
    template: str          # {0}, {1}... for the expressions
    exprs: list[Node]
    kind: str
    expect: str = "any"    # "400" for constructs that must be refused

    @property
    def text(self) -> str:
        return self.template.format(*(e.to_gql() for e in self.exprs))

    def constant_parts(self) -> list[str]:
        """Largest constant subexpressions with arguments: what folding evaluates while planning."""
        parts: list[str] = []

        def visit(node: Node) -> None:
            if node.children and node.is_constant():
                parts.append(node.to_gql())
                return
            for c in node.children:
                visit(c)

        for e in self.exprs:
            visit(e)
        return parts


@dataclass
class TlpCase:
    pattern: str
    items: str
    predicate: Node

    def queries(self) -> list[str]:
        p = self.predicate.to_gql()
        base = f"MATCH {self.pattern}"
        tail = f" RETURN {self.items}"
        return [base + tail, f"{base} WHERE {p}{tail}", f"{base} WHERE NOT ({p}){tail}", f"{base} WHERE ({p}) IS NULL{tail}"]

    def unpushed_query(self) -> str:
        """WHERE p written as NOT (NOT (p)): the same rows in three-valued logic, but the rewriter
        pushes into the pattern only equalities and labels at the top of a WHERE, so nothing of
        p is pushed."""
        p = self.predicate.to_gql()
        return f"MATCH {self.pattern} WHERE NOT (NOT ({p})) RETURN {self.items}"


PATTERNS = [
    ("(a:A)", ["a"], []),
    ("(a)", ["a"], []),
    ("(a:A)-[e:E]->(b)", ["a", "b"], ["e"]),
    ("(a)-[e:E]-(b)", ["a", "b"], ["e"]),
    ("(a)~[u:U]~(b)", ["a", "b"], ["u"]),
]


class Generator:
    def __init__(self, seed: int, max_depth: int = 4):
        self.rng = random.Random(seed)
        self.max_depth = max_depth

    def literal(self, t: str) -> Node:
        pool = list(LITERALS[t])
        if t == "num":
            pool += LITERALS["int"]
        if t == "any":
            pool += [v for values in LITERALS.values() for v in values]
        return Node(self.rng.choice(pool), type=t)

    def leaf(self, t: str, nodes: list[str]) -> Node:
        keys = [k for k, kt in PROPERTIES.items() if t in FITS[kt]]
        if nodes and keys and self.rng.random() < 0.6:
            return Node(f"{self.rng.choice(nodes)}.{self.rng.choice(keys)}", type=t, reads_data=True)
        return self.literal(t)

    def build(self, form: Form, nodes: list[str], edges: list[str], depth: int) -> Node:
        children = []
        for a in form.args:
            if a == "node":
                children.append(Node(self.rng.choice(nodes), type="node", reads_data=True))
            elif a == "edge":
                children.append(Node(self.rng.choice(edges), type="edge", reads_data=True))
            elif a == "label":
                children.append(Node(self.rng.choice(LABELS), type="label"))
            elif a.startswith("lit:"):
                children.append(self.literal(a[4:]))
            else:
                children.append(self.expr(a, nodes, edges, depth + 1))
        return Node(form.template, children, type=form.returns, aggregate=form.aggregate)

    def expr(self, t: str, nodes: list[str], edges: list[str], depth: int = 0, allow_aggregate: bool = False) -> Node:
        if depth >= self.max_depth or self.rng.random() < 0.3:
            return self.leaf(t, nodes)
        forms = [f for f in FORMS if t in FITS[f.returns] and (allow_aggregate or not f.aggregate)
                 and ("node" not in f.args or nodes) and ("edge" not in f.args or edges)]
        return self.build(self.rng.choice(forms), nodes, edges, depth)

    def aggregate(self, t: str, nodes: list[str], edges: list[str]) -> Node:
        """An aggregate at the root, whose arguments may read any bound variable."""
        forms = [f for f in FORMS if f.aggregate and t in FITS[f.returns]]
        return self.build(self.rng.choice(forms), nodes, edges, 1)

    def items(self, nodes: list[str], edges: list[str], allow_aggregate: bool = False) -> tuple[str, list[Node]]:
        count = self.rng.randint(1, 3)
        exprs = [self.expr("any", nodes, edges, 1, allow_aggregate) for _ in range(count)]
        return ", ".join(f"{{{i}}} AS v{i}" for i in range(count)), exprs

    def query(self) -> GenQuery:
        """The classic query of the seed, or with SHAPE_SHARE probability a query of one of SHAPES.
        The shape draw comes after every classic draw, so a seed that keeps its classic query gets
        the same one it always got."""
        classic = self.classic_query()
        if self.rng.random() < SHAPE_SHARE:
            return self.shape_query()
        return classic

    def classic_query(self) -> GenQuery:
        kind = self.rng.choice(["constant", "match_return", "where", "let", "filter", "order_statement",
                                "aggregate", "group", "unsupported", "unsupported_nested"])
        pattern, nodes, edges = self.rng.choice(PATTERNS)
        if kind == "constant":
            items, exprs = self.items([], [])
            return GenQuery("RETURN " + items, exprs, kind)
        if kind == "unsupported":
            return GenQuery(self.rng.choice(NOT_SUPPORTED_QUERIES).replace("{", "{{").replace("}", "}}"), [], kind, "400")
        if kind == "unsupported_nested":
            cond = self.expr("bool", nodes, edges, 1)
            return GenQuery(f"MATCH {pattern} WHERE {{0}} AND PROPERTY_EXISTS({nodes[0]}, i) RETURN {nodes[0]}.i", [cond], kind, "400")
        if kind == "match_return":
            items, exprs = self.items(nodes, edges)
            return GenQuery(f"MATCH {pattern} RETURN " + items, exprs, kind)
        if kind == "where":
            cond = self.expr("bool", nodes, edges, 1)
            items, exprs = self.items(nodes, edges)
            # The predicate takes the placeholder after the items'.
            return GenQuery(f"MATCH {pattern} WHERE {{{len(exprs)}}} RETURN " + items, exprs + [cond], kind)
        if kind == "let":
            value = self.expr("any", nodes, edges, 1)
            return GenQuery(f"MATCH {pattern} LET x = {{0}} RETURN {nodes[0]}.i AS k, x", [value], kind)
        if kind == "filter":
            cond = self.expr("bool", nodes, edges, 1)
            return GenQuery(f"MATCH {pattern} FILTER {{0}} RETURN {nodes[0]}.i AS k", [cond], kind)
        if kind == "order_statement":
            key = self.expr("any", nodes, edges, 1)
            return GenQuery(f"MATCH {pattern} LET k = {nodes[0]}.i ORDER BY {{0}} RETURN k", [key], kind)
        if kind == "aggregate":
            items, exprs = self.items(nodes, edges, allow_aggregate=True)
            return GenQuery(f"MATCH {pattern} RETURN " + items, exprs, kind)
        # group: with GROUP BY the server refuses any variable read outside an aggregate unless it
        # is a grouping key, so the value is always an aggregate at its root.
        value = self.aggregate("num", nodes, edges)
        return GenQuery(f"MATCH {pattern} RETURN {nodes[0]}.b AS g, {{0}} AS v GROUP BY g", [value], kind)

    def tlp_case(self) -> TlpCase:
        pattern, nodes, edges = self.rng.choice(PATTERNS)
        items = ", ".join(f"ELEMENT_ID({n}) AS id_{n}" for n in nodes)
        return TlpCase(pattern, items, self.expr("bool", nodes, edges, 1))

    def shape_query(self) -> GenQuery:
        builders = {
            "select": self.select_query,
            "long_list": self.long_list_query,
            "in_list": self.in_list_query,
            "nested_list": self.nested_list_query,
            "collect": self.collect_query,
            "order_by": self.order_by_query,
            "wide_sort": self.wide_sort_query,
            "wide_distinct": self.wide_distinct_query,
        }
        return builders[self.rng.choice(SHAPES)]()

    def list_size(self) -> int:
        low, high = self.rng.choice(LIST_BANDS)
        return self.rng.randint(low, high)

    def numeric_element(self) -> Node:
        if self.rng.random() < 0.5:
            return Node(str(self.rng.randint(0, 999)), type="int")
        return Node(f"{self.rng.randint(0, 999)}.{self.rng.randint(0, 9)}", type="num")

    def list_element(self) -> Node:
        if self.rng.random() < 0.7:
            return self.numeric_element()
        return Node(self.rng.choice(["''", "'a'", "'x'", "'Ñuñoa'"]), type="str")

    def select_query(self) -> GenQuery:
        """A SELECT statement. The grammar accepts it and the builder refuses it with a 400."""
        template = self.rng.choice(SELECT_QUERIES)
        exprs = [self.expr("any", [], [], 1) for _ in range(template.count("{"))]
        return GenQuery(template, exprs, "select", "400")

    def long_list_query(self) -> GenQuery:
        size = self.list_size()
        return GenQuery("RETURN {0} AS v0", [list_node([self.list_element() for _ in range(size)])], "long_list")

    def in_list_query(self) -> GenQuery:
        pattern, nodes, _ = self.rng.choice(PATTERNS)
        left = Node(f"{nodes[0]}.{self.rng.choice(NUMERIC_KEYS)}", type="num", reads_data=True)
        members = list_node([self.numeric_element() for _ in range(self.list_size())])
        cond = Node("{0} IN {1}", [left, members], type="bool")
        if self.rng.random() < 0.5:
            return GenQuery(f"MATCH {pattern} WHERE {{0}} RETURN {nodes[0]}.i AS k", [cond], "in_list")
        return GenQuery(f"MATCH {pattern} RETURN {{0}} AS found", [cond], "in_list")

    def nested_list_query(self) -> GenQuery:
        inner = []
        for _ in range(self.rng.randint(2, 3)):
            size = self.rng.choice(NESTED_SIZES)
            inner.append(list_node([self.list_element() for _ in range(size)]))
        return GenQuery("RETURN {0} AS v0", [list_node(inner)], "nested_list")

    def collect_query(self) -> GenQuery:
        pattern = self.rng.choice(COLLECT_PATTERNS)
        value = Node(f"{self.rng.choice(['a', 'b', 'c'])}.{self.rng.choice(list(PROPERTIES))}", type="any", reads_data=True)
        if self.rng.random() < 0.5:
            return GenQuery(f"MATCH {pattern} RETURN COLLECT({{0}}) AS v0", [value], "collect")
        member = Node(str(self.rng.randint(0, 9)), type="int")
        return GenQuery(f"MATCH {pattern} RETURN {{0}} IN COLLECT({{1}}) AS found", [member, value], "collect")

    def order_by_query(self) -> GenQuery:
        """Several sort keys, one of them repeated with the other direction (the first occurrence
        and its direction win), and returned values; sometimes a LIMIT."""
        pattern, nodes, _ = self.rng.choice(PATTERNS)
        keys = [(self.rng.choice(nodes), self.rng.choice(list(PROPERTIES)), self.rng.random() < 0.5)
                for _ in range(self.rng.randint(2, 4))]
        var, key, ascending = self.rng.choice(keys)
        if self.rng.random() < 0.5:
            keys.append((var, key, not ascending))
        exprs: list[Node] = []
        order: list[str] = []
        for var, key, ascending in keys:
            exprs.append(Node(f"{var}.{key}", type="any", reads_data=True))
            direction = "ASC" if ascending else "DESC"
            order.append(f"{{{len(exprs) - 1}}} {direction}")
        returned: list[str] = []
        for i in range(self.rng.randint(1, 2)):
            exprs.append(Node(f"{self.rng.choice(nodes)}.{self.rng.choice(list(PROPERTIES))}", type="any", reads_data=True))
            returned.append(f"{{{len(exprs) - 1}}} AS v{i}")
        limit = f" LIMIT {self.rng.randint(1, 5)}" if self.rng.random() < 0.3 else ""
        template = f"MATCH {pattern} RETURN {', '.join(returned)} ORDER BY {', '.join(order)}{limit}"
        return GenQuery(template, exprs, "order_by")

    def wide_sort_query(self) -> GenQuery:
        """A sort whose row holds a target number of values: distinct keys that no node has (they
        read NULL and tie), real properties returned, and a repeated key that counts once. Its
        expectation follows from the count: a row of more than MAX_SORT_VALUES is refused with a 400.
        The returned values are not aliased: an aliased value is a value of its own even when it
        reads a key, while a property read that is also a key is one value. The keys are written in
        the template, so the reducer has nothing to shrink in it."""
        pattern = self.rng.choice(["(a:A)", "(a)"])
        target = self.rng.choice(WIDE_TARGETS)
        real = self.rng.sample(list(PROPERTIES), self.rng.randint(0, 2))
        count = max(1, target - len(real))
        keys = [f"a.p{i}" for i in range(count)]
        ascending = [self.rng.random() < 0.5 for _ in keys]
        order = [f"{key} {'ASC' if asc else 'DESC'}" for key, asc in zip(keys, ascending)]
        for i in self.rng.sample(range(count), min(count, self.rng.randint(0, 2))):
            order.append(f"{keys[i]} {'DESC' if ascending[i] else 'ASC'}")
        returned = [f"a.{p}" for p in real] or [keys[0]]
        values = sort_row_values(keys, returned)
        expect = "400" if values > MAX_SORT_VALUES else "any"
        return GenQuery(f"MATCH {pattern} RETURN {', '.join(returned)} ORDER BY {', '.join(order)}", [], "wide_sort", expect)

    def wide_distinct_query(self) -> GenQuery:
        """RETURN DISTINCT with a target number of aliased columns: real properties of a, which make
        rows differ, and properties no node has, which read NULL; the pattern with b repeats every row
        of a. Each aliased column is one value of the row, also when two read the same property, so
        a row of more than MAX_DISTINCT_VALUES columns is refused with a 400. Sometimes the rows are
        sorted by the first column: the sorted row holds the same values, within the sort's larger
        limit. The columns are written in the template, so the reducer has nothing to shrink in it."""
        pattern = self.rng.choice(["(a:A)", "(a)", "(a:A), (b)"])
        target = self.rng.choice(WIDE_DISTINCT_TARGETS)
        real = [f"a.{p}" for p in self.rng.sample(list(PROPERTIES), min(target, self.rng.randint(0, 3)))]
        columns = real + [f"a.p{i}" for i in range(target - len(real))]
        self.rng.shuffle(columns)
        items = ", ".join(f"{column} AS v{i}" for i, column in enumerate(columns))
        order = " ORDER BY v0" if self.rng.random() < 0.3 else ""
        expect = "400" if len(columns) > MAX_DISTINCT_VALUES else "any"
        return GenQuery(f"MATCH {pattern} RETURN DISTINCT {items}{order}", [], "wide_distinct", expect)
