import unittest

import oracles
from server import Outcome


class FakeServer:
    def __init__(self, answers):
        self.answers = answers

    def query(self, text, timeout=60.0):
        return self.answers[text]


class Q:
    def __init__(self, text, parts=()):
        self.text = text
        self._parts = list(parts)

    def constant_parts(self):
        return self._parts


def result(*rows, header=("v",)):
    return Outcome("result", 200, list(header), [list(r) for r in rows])


class OracleTest(unittest.TestCase):
    def test_same_rows_in_another_order_are_equal(self):
        self.assertTrue(oracles.rows_equal([["1"], ["2"]], [["2"], ["1"]]))

    def test_close_floats_are_equal(self):
        self.assertTrue(oracles.rows_equal([["0.30000000000000004"]], [["0.3"]]))

    def test_different_rows_are_a_finding(self):
        q = Q("q")
        on, off = FakeServer({"q": result(["1"])}), FakeServer({"q": result(["2"])})
        self.assertEqual(oracles.compare_optimization(on, off, q)["kind"], "result_difference")

    def test_folding_error_with_a_failing_constant_is_accepted(self):
        q = Q("q", parts=["LEFT('abc', -1)"])
        on = FakeServer({"q": Outcome("error", 500, body="Error in query execution")})
        off = FakeServer({"q": result(["x"]), "RETURN LEFT('abc', -1) AS v": Outcome("exec_error", 200, ["v"], [])})
        self.assertIsNone(oracles.compare_optimization(on, off, q))

    def test_folding_error_without_a_failing_constant_is_a_finding(self):
        q = Q("q", parts=["1 + 2"])
        on = FakeServer({"q": Outcome("error", 500)})
        off = FakeServer({"q": result(["3"]), "RETURN 1 + 2 AS v": result(["3"])})
        self.assertEqual(oracles.compare_optimization(on, off, q)["kind"], "outcome_difference")

    class Case:
        def queries(self):
            return ["base", "p", "notp", "null"]

        def unpushed_query(self):
            return "unpushed"

    def test_tlp_partition_that_loses_a_row_is_a_finding(self):
        s = FakeServer({"base": result(["1"], ["2"]), "p": result(["1"]), "notp": result(), "null": result(),
                        "unpushed": result(["1"])})
        self.assertEqual(oracles.check_tlp(s, self.Case())["kind"], "tlp_difference")

    def test_tlp_difference_that_the_unpushed_predicate_removes_is_the_push(self):
        # The pushed WHERE p lost row 1; written so that nothing is pushed, it keeps it.
        s = FakeServer({"base": result(["1"], ["2"]), "p": result(), "notp": result(["2"]), "null": result(),
                        "unpushed": result(["1"])})
        self.assertEqual(oracles.check_tlp(s, self.Case())["kind"], "tlp_push_difference")

    def test_tlp_partition_that_matches_is_clean(self):
        s = FakeServer({"base": result(["1"], ["2"]), "p": result(["1"]), "notp": result(["2"]), "null": result()})
        self.assertIsNone(oracles.check_tlp(s, self.Case()))


if __name__ == "__main__":
    unittest.main()
