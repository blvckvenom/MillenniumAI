"""Oracle inputs that a server can produce and that must neither hide a difference nor invent one:
answers whose rows did not parse, crashes in a follow-up query, numbers printed in other forms."""
import unittest
from collections import Counter

import oracles
from generator import Generator
from server import Outcome
from test_oracles import FakeServer, Q, result


def unparsed(body):
    """A 200 answer whose CSV did not parse: header and rows are None, never []."""
    return Outcome("result", 200, None, None, body=body, detail="answer not parseable as CSV, rows not comparable")


class Case:
    def queries(self):
        return ["base", "p", "notp", "null"]

    def unpushed_query(self):
        return "unpushed"


class RowsEqualInputsTest(unittest.TestCase):
    def test_integers_are_compared_exactly(self):
        # A float tolerance would take an off-by-one at the 56-bit limit for agreement.
        self.assertFalse(oracles.rows_equal([["72057594037927936"]], [["72057594037927935"]]))
        self.assertTrue(oracles.rows_equal([["+7"], ["-0"]], [["7"], ["0"]]))

    def test_text_that_python_would_read_as_a_number_is_text(self):
        self.assertFalse(oracles.rows_equal([["  7  "]], [["7"]]))
        self.assertFalse(oracles.rows_equal([["1_0"]], [["10"]]))
        self.assertFalse(oracles.rows_equal([["٣.5"]], [["3.5"]]))  # ARABIC-INDIC DIGIT THREE

    def test_an_integer_and_a_float_are_different_values(self):
        self.assertFalse(oracles.rows_equal([["3"]], [["3E0"]]))

    def test_close_floats_pair_up_even_when_their_text_sorts_apart(self):
        # As text, "1E1" sorts before "5.5E0" and "9.999999999999998E0" after it.
        self.assertTrue(oracles.rows_equal([["9.999999999999998E0"], ["5.5E0"]], [["1E1"], ["5.5E0"]]))

    def test_a_large_answer_with_close_floats_pairs_in_value_order(self):
        # More rows than are ever paired one against all: only the order by value pairs them.
        n = oracles._MATCH_LIMIT + 100
        a = [[f"{k * 10}.0"] for k in range(1, n + 1)]
        b = [[repr(k * 10 * (1 - 1e-15))] for k in range(1, n + 1)]
        self.assertTrue(oracles.rows_equal(a, b))
        self.assertFalse(oracles.rows_equal(a, b[:-1] + [["1.5"]]))

    def test_close_floats_pair_up_across_columns(self):
        a = [["1.0000000000000004E0", "a"], ["1.0000000000000002E0", "b"]]
        b = [["1E0", "a"], ["1.0000000000000006E0", "b"]]
        self.assertTrue(oracles.rows_equal(a, b))
        self.assertFalse(oracles.rows_equal(a, [["1E0", "a"], ["1E0", "c"]]))

    def test_nan_and_infinity_as_the_server_prints_them(self):
        self.assertTrue(oracles.rows_equal([["NaN"], ["-INF"]], [["-INF"], ["NaN"]]))
        self.assertFalse(oracles.rows_equal([["NaN"]], [["INF"]]))


class OptimizationInputsTest(unittest.TestCase):
    def test_rows_that_did_not_parse_are_skipped_not_agreed(self):
        q = Q("q")
        skipped = Counter()
        on = FakeServer({"q": unparsed("v\r\nx\ry\n")})
        off = FakeServer({"q": unparsed("v\nz\rw\n")})
        self.assertIsNone(oracles.compare_optimization(on, off, q, skipped=skipped))
        self.assertEqual(skipped, Counter({"not_comparable": 1}))

    def test_rows_that_did_not_parse_against_an_empty_answer_are_not_comparable(self):
        q = Q("q")
        skipped = Counter()
        on = FakeServer({"q": unparsed("v\nx\ry\n")})
        off = FakeServer({"q": result()})
        self.assertIsNone(oracles.compare_optimization(on, off, q, skipped=skipped))
        self.assertEqual(skipped["not_comparable"], 1)

    def test_identical_bodies_agree_even_when_they_did_not_parse(self):
        q = Q("q")
        skipped = Counter()
        on, off = FakeServer({"q": unparsed("v\nx\ry\n")}), FakeServer({"q": unparsed("v\nx\ry\n")})
        self.assertIsNone(oracles.compare_optimization(on, off, q, skipped=skipped))
        self.assertEqual(skipped, Counter())

    def test_a_constant_refused_alone_does_not_excuse_a_planning_error(self):
        q = Q("q", parts=["x"])
        on = FakeServer({"q": Outcome("error", 500)})
        off = FakeServer({"q": result(["1"]), "RETURN x AS v": Outcome("error", 400)})
        finding = oracles.compare_optimization(on, off, q)
        self.assertEqual(finding["kind"], "outcome_difference")
        self.assertEqual(finding["parts"], [{"part": "x", "alone": "error:400"}])

    def test_a_constant_that_crashes_alone_is_a_transport_finding(self):
        q = Q("q", parts=["LEFT('abc', -1)"])
        on = FakeServer({"q": Outcome("error", 500)})
        crash = Outcome("crash", detail="process exited after answering")
        off = FakeServer({"q": result(["1"]), "RETURN LEFT('abc', -1) AS v": crash})
        finding = oracles.compare_optimization(on, off, q)
        self.assertEqual(finding["kind"], "transport")
        self.assertEqual(finding["part"], "LEFT('abc', -1)")
        self.assertEqual(finding["alone"]["detail"], "process exited after answering")


class TlpInputsTest(unittest.TestCase):
    def test_a_partition_with_rows_that_did_not_parse_is_skipped(self):
        for broken in ("base", "p"):
            answers = {"base": result(["1"]), "p": result(["1"]), "notp": result(), "null": result(),
                       "unpushed": result(["1"])}
            answers[broken] = unparsed("id\nx\ry\n")
            skipped = Counter()
            self.assertIsNone(oracles.check_tlp(FakeServer(answers), Case(), skipped=skipped), broken)
            self.assertEqual(skipped, Counter({"not_comparable": 1}), broken)

    def test_an_error_in_the_partition_is_counted_as_skipped(self):
        s = FakeServer({"base": result(["1"]), "p": result(["1"]), "notp": result(),
                        "null": Outcome("error", 400)})
        skipped = Counter()
        self.assertIsNone(oracles.check_tlp(s, Case(), skipped=skipped))
        self.assertEqual(skipped, Counter({"error": 1}))

    def test_an_unpushed_answer_that_did_not_parse_attributes_nothing(self):
        # WHERE p added row 1; read as empty, the unparsed rewrite would blame the push.
        s = FakeServer({"base": result(["2"]), "p": result(["1"]), "notp": result(["2"]), "null": result(),
                        "unpushed": unparsed("id\nx\ry\n")})
        finding = oracles.check_tlp(s, Case())
        self.assertEqual(finding["kind"], "tlp_difference")
        self.assertIsNone(finding["unpushed_rows"])

    def test_a_crash_on_the_unpushed_query_is_a_transport_finding(self):
        s = FakeServer({"base": result(["1"], ["2"]), "p": result(["1"]), "notp": result(), "null": result(),
                        "unpushed": Outcome("crash", detail="process exited")})
        finding = oracles.check_tlp(s, Case())
        self.assertEqual(finding["kind"], "transport")
        self.assertEqual(finding["unpushed"], "unpushed")


class GeneratedCasesTest(unittest.TestCase):
    """The oracles take what the generator makes, not only the stubs above."""

    def test_a_generated_query_checks_each_constant_part_alone(self):
        q = next(q for q in (Generator(seed).query() for seed in range(1, 500))
                 if q.expect == "any" and len(q.constant_parts()) >= 1)
        alone = {f"RETURN {part} AS v": result(["1"]) for part in q.constant_parts()}
        on = FakeServer({q.text: Outcome("error", 500)})
        finding = oracles.compare_optimization(on, FakeServer({q.text: result(["1"]), **alone}), q)
        self.assertEqual([p["part"] for p in finding["parts"]], q.constant_parts())
        alone[f"RETURN {q.constant_parts()[-1]} AS v"] = Outcome("exec_error", 200, ["v"], [])
        self.assertIsNone(oracles.compare_optimization(on, FakeServer({q.text: result(["1"]), **alone}), q))

    def test_a_generated_tlp_case_attributes_a_push(self):
        case = Generator(3).tlp_case()
        base, p, notp, null = case.queries()
        s = FakeServer({base: result(["1"], ["2"]), p: result(), notp: result(["2"]), null: result(),
                        case.unpushed_query(): result(["1"])})
        finding = oracles.check_tlp(s, case)
        self.assertEqual(finding["kind"], "tlp_push_difference")
        self.assertIn("WHERE NOT (NOT (", finding["unpushed"])


if __name__ == "__main__":
    unittest.main()
