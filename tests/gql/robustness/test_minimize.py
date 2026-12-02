import unittest

from generator import GenQuery, Node
from minimize import minimize


def tree() -> Node:
    trim = Node("TRIM({0})", [Node("a.s", type="str", reads_data=True)], type="str")
    left = Node("LEFT({0}, {1})", [trim, Node("a.i", type="int", reads_data=True)], type="str")
    return Node("{0} || {1}", [left, Node("'x'", type="str")], type="str")


class MinimizeTest(unittest.TestCase):
    def test_keeps_only_what_the_failure_needs(self):
        q = GenQuery("MATCH (a:A) RETURN {0} AS v0", [tree()], "match_return")
        reduced = minimize(q, lambda c: "LEFT(" in c.text and "a.i" in c.text)
        self.assertIn("LEFT(", reduced.text)
        self.assertNotIn("TRIM", reduced.text)
        self.assertNotIn("||", reduced.text)

    def test_returns_the_query_when_nothing_can_go(self):
        q = GenQuery("RETURN {0} AS v0", [Node("1", type="int")], "constant")
        self.assertEqual(minimize(q, lambda c: True).text, "RETURN 1 AS v0")


if __name__ == "__main__":
    unittest.main()
