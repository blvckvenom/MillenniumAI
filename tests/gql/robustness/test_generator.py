import collections
import hashlib
import re
import unittest
from pathlib import Path

from catalog import EXCLUDED, FORMS
from generator import COLLECT_PATTERNS, MAX_DISTINCT_VALUES, MAX_SORT_VALUES, SHAPES, Generator, Node, TlpCase

# The pattern of a template ends at its first clause; the template holds placeholders where the
# expressions go, so nothing inside an expression can pass for a pattern variable.
PATTERN = re.compile(r"^MATCH (\S.*?) (?:WHERE|RETURN|LET|FILTER|ORDER BY) ")
PROPERTY_READ = re.compile(r"^([a-z]\w*)\.[a-z]\w*$")
VARIABLE = re.compile(r"^[a-z]\w*$")
FUZZ_DATA = Path(__file__).resolve().parent / "data/fuzz.gql"
# sha256 of the classic queries of seeds 1 to 200, as the generator wrote them before the shapes
# were added: a seed whose draw is not a shape keeps its classic query.
CLASSIC_DIGEST = "c532bc13333b745dc3f1f415041e35bf791bff8b2a2c15cef8540bc53ccb48d3"
# Expected 400 for a query of these kinds only: the refused constructs, sorts and DISTINCT rows.
REFUSED_KINDS = {"unsupported", "unsupported_nested", "select", "wide_sort", "wide_distinct"}


def pattern_variables(pattern: str) -> dict[str, set[str]]:
    """Variables a pattern binds: (v...) binds a node, [v...] an edge."""
    return {"node": set(re.findall(r"\(([a-z]\w*)", pattern)),
            "edge": set(re.findall(r"\[([a-z]\w*)", pattern))}


def unbound_reads(expr: Node, bound: dict[str, set[str]]) -> list[str]:
    """Leaves that name a variable the pattern does not bind with that kind, or that name one
    without saying they read data. A node or edge argument is the variable itself; a property
    read is the variable, a dot and the key, on a node or an edge."""
    problems = []
    everything = bound["node"] | bound["edge"]
    for n in expr.walk():
        if n.children:
            continue
        prop = PROPERTY_READ.match(n.text)
        if n.type in ("node", "edge"):
            var, allowed = n.text, bound[n.type]
        elif prop:
            var, allowed = prop.group(1), everything
        elif n.reads_data and VARIABLE.match(n.text):
            var, allowed = n.text, everything
        elif n.reads_data:
            problems.append(f"{n.text!r} reads data but is neither a variable nor a property read")
            continue
        else:
            continue
        if var not in allowed:
            problems.append(f"{n.text!r} ({n.type}) is not bound by the pattern")
        if not n.reads_data:
            problems.append(f"{n.text!r} names a variable but does not read data")
    return problems


def repeats_with_other_direction(order_by: str) -> bool:
    """True when a sort key comes again with the other direction."""
    seen: dict[str, str] = {}
    for key, direction in re.findall(r"([a-z]\.\w+) (ASC|DESC)", order_by):
        if seen.setdefault(key, direction) != direction:
            return True
    return False


def fuzz_nodes_by_label() -> dict[str, int]:
    """Node counts of data/fuzz.gql by label; "*" counts every node."""
    counts: collections.Counter = collections.Counter()
    for line in FUZZ_DATA.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens or "->" in tokens[0] or "~" in tokens[0]:
            continue
        counts["*"] += 1
        label = [t for t in tokens[1:] if t.startswith(":")]
        if label:
            counts[label[0][1:]] += 1
    return counts


def pattern_rows(pattern: str, nodes: dict[str, int]) -> int:
    """Rows of a pattern of disconnected nodes: the product of the node counts it allows."""
    rows = 1
    for part in pattern.split(", "):
        label = re.search(r":(\w+)", part)
        rows *= nodes[label.group(1)] if label else nodes["*"]
    return rows


class GeneratorTest(unittest.TestCase):
    def test_same_seed_same_queries(self):
        a, b = Generator(11), Generator(11)
        self.assertEqual([a.query().text for _ in range(50)], [b.query().text for _ in range(50)])

    def test_classic_queries_of_old_seeds_are_unchanged(self):
        texts = [Generator(s).classic_query().text for s in range(1, 201)]
        self.assertEqual(hashlib.sha256("\n".join(texts).encode()).hexdigest(), CLASSIC_DIGEST)

    def test_a_query_is_its_classic_query_or_a_shape(self):
        for seed in range(1, 301):
            q = Generator(seed).query()
            if q.kind not in SHAPES:
                self.assertEqual(q.text, Generator(seed).classic_query().text, seed)

    def test_only_bound_variables(self):
        # The server refuses a read of an unbound variable with a 400. A refused construct of the
        # catalog has no expressions; the others, also the ones that must end in 400 for another
        # reason, use only what their own pattern binds. A SELECT is refused before any of its
        # items is read, so its items are not checked against a pattern.
        g = Generator(3)
        checked = 0
        for _ in range(500):
            q = g.query()
            if q.kind in ("unsupported", "select"):
                continue
            if q.template.startswith("MATCH"):
                m = PATTERN.match(q.template)
                self.assertIsNotNone(m, q.template)
                pattern, rest = m.group(1), q.template[m.end(1):]
            else:
                pattern, rest = "", q.template
            bound = pattern_variables(pattern)
            for e in q.exprs:
                self.assertEqual(unbound_reads(e, bound), [], q.text)
            own = set(re.findall(r"\b([a-z]\w*)\.[a-z]", re.sub(r"\{\d+\}", "", rest)))
            self.assertLessEqual(own, bound["node"] | bound["edge"], q.template)
            checked += 1
        self.assertGreater(checked, 400)

    def test_tlp_predicates_use_only_bound_variables(self):
        g = Generator(17)
        for _ in range(400):
            case = g.tlp_case()
            bound = pattern_variables(case.pattern)
            self.assertTrue(bound["node"], case.pattern)
            self.assertEqual(unbound_reads(case.predicate, bound), [], case.queries()[1])
            items = re.findall(r"ELEMENT_ID\(([^)]*)\)", case.items)
            self.assertTrue(items, case.items)
            self.assertLessEqual(set(items), bound["node"], case.items)

    def test_tlp_queries_partition_the_pattern(self):
        predicate = Node("{0} > {1}", [Node("a.i", type="int", reads_data=True), Node("0", type="int")], type="bool")
        case = TlpCase("(a:A)", "ELEMENT_ID(a) AS id_a", predicate)
        self.assertEqual(case.queries(), [
            "MATCH (a:A) RETURN ELEMENT_ID(a) AS id_a",
            "MATCH (a:A) WHERE a.i > 0 RETURN ELEMENT_ID(a) AS id_a",
            "MATCH (a:A) WHERE NOT (a.i > 0) RETURN ELEMENT_ID(a) AS id_a",
            "MATCH (a:A) WHERE (a.i > 0) IS NULL RETURN ELEMENT_ID(a) AS id_a",
        ])
        self.assertEqual(case.unpushed_query(), "MATCH (a:A) WHERE NOT (NOT (a.i > 0)) RETURN ELEMENT_ID(a) AS id_a")

    def test_every_form_is_reachable(self):
        g = Generator(5)
        seen = set()
        for _ in range(20000):
            q = g.query()
            for e in q.exprs:
                for n in e.walk():
                    seen.add(n.text)
        missing = [f.name for f in FORMS if f.template not in seen]
        self.assertEqual(missing, [])

    def test_catalog_names_are_unique(self):
        names = [f.name for f in FORMS]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(set(EXCLUDED) & {t for f in FORMS for t in f.expr_types})

    def test_group_values_read_data_only_inside_an_aggregate(self):
        # CheckGroupVars refuses a variable read outside an aggregate with a 400.
        def outside(node):
            if node.aggregate:
                return 0
            own = 1 if node.reads_data and not node.children else 0
            return own + sum(outside(c) for c in node.children)

        g = Generator(9)
        groups = [q for q in (g.query() for _ in range(3000)) if q.kind == "group"]
        self.assertGreater(len(groups), 100)
        self.assertEqual([q.text for q in groups if outside(q.exprs[0])], [])

    def test_list_elements_are_literals(self):
        g = Generator(13)
        for _ in range(3000):
            for e in g.query().exprs:
                for n in e.walk():
                    if n.text == "{0} IN [{1}, {2}]":
                        self.assertTrue(all(not c.children and not c.reads_data for c in n.children[1:]), n.to_gql())

    def test_list_elements_are_constants_and_never_negative(self):
        g = Generator(19)
        lists = 0
        for _ in range(1500):
            q = g.query()
            for e in q.exprs:
                for n in e.walk():
                    if n.type != "list":
                        continue
                    lists += 1
                    for c in n.children:
                        # An element is a literal, or a list of them (the list is checked on its own).
                        if not (c.type == "list" or (not c.children and not c.reads_data)) or "-" in c.text:
                            self.fail(f"list element {c.text!r} is not a literal")
                    if q.kind == "in_list":
                        self.assertTrue(all(c.type in ("int", "num") for c in n.children))
        self.assertGreater(lists, 100)

    def test_each_shape_appears_in_the_seed_range(self):
        kinds = collections.Counter(Generator(seed).query().kind for seed in range(1, 1001))
        for shape in SHAPES:
            self.assertGreater(kinds[shape], 0, shape)

    def test_list_sizes_cover_the_storage_limits(self):
        g = Generator(21)
        sizes = set()
        for _ in range(3000):
            q = g.query()
            if q.kind in ("long_list", "in_list"):
                sizes |= {len(n.children) for e in q.exprs for n in e.walk() if n.type == "list"}
        self.assertTrue(set(range(31, 35)) <= sizes, sorted(sizes)[:20])
        self.assertTrue(set(range(255, 259)) <= sizes)
        self.assertTrue(any(1000 <= s <= 5000 for s in sizes))
        self.assertGreaterEqual(max(sizes), 4000)
        self.assertLessEqual(max(sizes), 5000)

    def test_select_queries_are_expected_to_be_refused(self):
        g = Generator(31)
        selects = [q for q in (g.query() for _ in range(2000)) if q.kind == "select"]
        self.assertGreater(len(selects), 20)
        for q in selects:
            self.assertEqual(q.expect, "400")
            self.assertTrue(q.text.startswith("SELECT "), q.text)

    def test_only_refused_shapes_expect_a_400(self):
        g = Generator(41)
        for _ in range(3000):
            q = g.query()
            if q.expect == "400":
                self.assertIn(q.kind, REFUSED_KINDS, q.text)

    def test_wide_sorts_on_both_sides_of_the_row_limit(self):
        g = Generator(51)
        values_seen = set()
        for _ in range(3000):
            q = g.query()
            if q.kind != "wide_sort":
                continue
            # The keys and the returned values are property reads of a, and a repeated key is one read.
            values = len(set(re.findall(r"\ba\.\w+", q.text)))
            values_seen.add(values)
            self.assertEqual(q.expect, "400" if values > MAX_SORT_VALUES else "any", q.text)
        self.assertIn(511, values_seen)
        self.assertIn(512, values_seen)

    def test_wide_distincts_on_both_sides_of_the_row_limit(self):
        g = Generator(91)
        columns_seen = collections.Counter()
        for _ in range(3000):
            q = g.query()
            if q.kind != "wide_distinct":
                continue
            self.assertRegex(q.text, r"^MATCH \S.*? RETURN DISTINCT a\.\w+ AS v0")
            # Every column is aliased, and each alias is one value of the row.
            columns = len(re.findall(r" AS v\d+", q.text))
            columns_seen[columns] += 1
            self.assertEqual(q.expect, "400" if columns > MAX_DISTINCT_VALUES else "any", q.text)
        self.assertIn(MAX_DISTINCT_VALUES, columns_seen)
        self.assertIn(MAX_DISTINCT_VALUES + 1, columns_seen)
        self.assertGreater(sum(n for c, n in columns_seen.items() if c <= MAX_DISTINCT_VALUES), 20)

    def test_sort_keys_repeat_with_the_other_direction(self):
        g = Generator(61)
        orders = collections.Counter()
        for _ in range(3000):
            q = g.query()
            if q.kind in ("order_by", "wide_sort"):
                order_by = q.text.split(" ORDER BY ", 1)[1].split(" LIMIT ")[0]
                orders[(q.kind, repeats_with_other_direction(order_by))] += 1
        self.assertGreater(orders[("order_by", True)], 20)
        self.assertGreater(orders[("wide_sort", True)], 5)

    def test_order_by_shape_binds_its_keys(self):
        g = Generator(71)
        checked = 0
        for _ in range(1500):
            q = g.query()
            if q.kind != "order_by":
                continue
            m = PATTERN.match(q.template)
            self.assertIsNotNone(m, q.template)
            bound = pattern_variables(m.group(1))
            self.assertGreaterEqual(len(q.exprs), 3)
            for e in q.exprs:
                self.assertEqual(unbound_reads(e, bound), [], q.text)
            checked += 1
        self.assertGreater(checked, 40)

    def test_collect_patterns_give_at_least_256_rows_on_the_fuzz_data(self):
        nodes = fuzz_nodes_by_label()
        self.assertEqual(nodes["*"], 11)
        for pattern in COLLECT_PATTERNS:
            self.assertGreaterEqual(pattern_rows(pattern, nodes), 256, pattern)

    def test_collect_queries_use_the_collect_patterns(self):
        g = Generator(81)
        found = collections.Counter()
        for _ in range(2000):
            q = g.query()
            if q.kind == "collect":
                pattern = re.match(r"MATCH (.*?) RETURN", q.text).group(1)
                self.assertIn(pattern, COLLECT_PATTERNS)
                found["IN" if " IN " in q.text else "plain"] += 1
        self.assertGreater(found["IN"], 10)
        self.assertGreater(found["plain"], 10)


if __name__ == "__main__":
    unittest.main()
