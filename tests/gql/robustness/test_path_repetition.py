"""Limits on the repetition counts of SPARQL and MQL paths, against a real server."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

COUNT_LIMIT = "it must be a whole number from 0 to 100"
BUDGET_LIMIT = "the path repetitions of this query would expand to more than 1000 path steps"
OBJECT_COPY_LIMIT = ("copying the path of a predicate for each of its objects would take this query past "
                     "1000 path steps")
AUTOMATON_LIMIT = "the automaton of a path of this query would have more than 4096 states"


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class PathRepetitionLimitTest(unittest.TestCase):
    # The parsers expand a repetition count into that many copies of the path while they build the
    # plan, where the query timeout does not reach: p{20000} held a Release worker 17.8 s, and the
    # nesting ((p{30}){30}){30}, 27,000 copies, 33.6 s under a timeout of 1 s. A count is at most
    # 100, and the copies of all the repetitions of one query, sized by the nodes of the path they
    # copy, at most 1000 path steps. Both refusals are the client's error, a 400 that names the
    # limit. The suites write counts of 4 at most. Within that budget a path can still need an
    # automaton exponential in its size, when the plan turns it into a DFA: (p|q)*/p/(p|q){18},
    # 54 steps, needs one state per choice of the last 19 steps and held a Release worker 130 s.
    # The DFA may have 4096 states, and the conversion stops when the query times out.
    def run_cases(self, endpoint: str, data_name: str, data: str, answered: list[tuple[str, list]],
                  refused: list[tuple[str, str]]) -> None:
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / data_name
        source.write_text(data)
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint=endpoint)
        server.start()
        try:
            got_answered = [(query, rows, server.query(query)) for query, rows in answered]
            got_refused = []
            for query, expected in refused:
                start = time.monotonic()
                outcome = server.query(query, timeout=20)
                got_refused.append((query, expected, outcome, time.monotonic() - start))
            alive = server.alive()
        finally:
            server.stop()
        self.assertTrue(alive)
        for query, rows, outcome in got_answered:
            self.assertEqual((outcome.kind, outcome.rows), ("result", rows), (query, outcome))
        for query, expected, outcome, seconds in got_refused:
            self.assertEqual((outcome.kind, outcome.http_status), ("error", 400), (query, outcome))
            self.assertIn(expected, outcome.body, query)
            # Refused before any copy is made, not after making them.
            self.assertLess(seconds, 5, query)
        shutil.rmtree(root)

    def test_sparql(self):
        p = "<http://x/p>"
        q = "<http://x/q>"
        s1 = "<http://x/s1>"
        chain = "".join(f"<http://x/s{i}> {p} <http://x/s{i + 1}> .\n" for i in range(1, 4))

        def select(path: str) -> str:
            return f"SELECT ?o WHERE {{ {s1} {path} ?o }}"

        self.run_cases("sparql", "data.ttl", chain, [
            (select(f"{p}{{3}}"), [["<http://x/s4>"]]),
            (select(f"{p}{{1,2}}"), [["<http://x/s2>"], ["<http://x/s3>"]]),
            # At the limit of a count.
            (select(f"{p}{{100}}"), []),
            (select(f"{p}{{100,}}"), []),
            (select(f"{p}{{0,100}}") + " LIMIT 1", [[s1]]),
            # 10 steps, then 90 copies of a sequence of 11 nodes: 1000 steps, the whole budget.
            (select(f"({p}{{10}}){{90}}"), []),
            # An object list with short paths, in both of its forms.
            (f"SELECT ?a ?b WHERE {{ {s1} {p}/{p} ?a, ?b }}", [["<http://x/s3>", "<http://x/s3>"]]),
            (f"SELECT ?x ?a ?b WHERE {{ {s1} {p} ?x ; {p}/{p} ?a, ?b }}",
             [["<http://x/s2>", "<http://x/s3>", "<http://x/s3>"]]),
            # A DFA of a few states, and one of thousands, under the limit.
            (select(f"({p}|{q})*/{p}/({p}|{q}){{2}}"), [["<http://x/s4>"]]),
            (select(f"({p}|{q})*/{p}/({p}|{q}){{10}}"), []),
        ], [
            (select(f"{p}{{101}}"), f"property path repetition count 101 is out of range: {COUNT_LIMIT}"),
            (select(f"{p}{{0,101}}"), f"property path repetition maximum 101 is out of range: {COUNT_LIMIT}"),
            (select(f"{p}{{101,}}"), f"property path repetition minimum 101 is out of range: {COUNT_LIMIT}"),
            (select(f"{p}{{,101}}"), f"property path repetition maximum 101 is out of range: {COUNT_LIMIT}"),
            # No number of steps is at least 3 and at most 1; it was read as {3}.
            (select(f"{p}{{3,1}}"), "the minimum 3 of a path repetition is greater than its maximum 1"),
            # One copy more than the budget.
            (select(f"({p}{{10}}){{91}}"), BUDGET_LIMIT),
            # Every count under the limit; nested, 27,930 steps.
            (select(f"(({p}{{30}}){{30}}){{30}}"), BUDGET_LIMIT),
            # Each path alone fits; the budget is the query's, subqueries included.
            (f"SELECT ?y WHERE {{ {s1} ({p}{{10}}){{50}} ?x . "
             f"{{ SELECT ?x ?y WHERE {{ ?x ({p}{{10}}){{50}} ?y }} }} }}", BUDGET_LIMIT),
            # Every object of a list after the first takes a copy of the path: the whole budget
            # again, once per object, in each form of an object list.
            (f"SELECT * WHERE {{ {s1} ({p}{{10}}){{90}} ?o1, ?o2 }}", OBJECT_COPY_LIMIT),
            (f"SELECT * WHERE {{ {s1} ({p}{{10}}){{90}} ?o1, [ {p} ?z ] }}", OBJECT_COPY_LIMIT),
            (f"SELECT * WHERE {{ {s1} {p} ?x ; ({p}{{10}}){{90}} ?o1, ?o2 }}", OBJECT_COPY_LIMIT),
            (f"SELECT * WHERE {{ {s1} ({p}{{10}}){{90}} ?o1, "
             + ", ".join(f"?o{i}" for i in range(2, 41)) + " }", OBJECT_COPY_LIMIT),
            # 54 steps; its DFA would have more than 500,000 states.
            (select(f"(<http://x/r>|(({p}|{q})*/{p}/({p}|{q}){{18}}))"), AUTOMATON_LIMIT),
        ])

    def test_mql(self):
        chain = "N1 :L\nN2 :L\nN3 :L\nN4 :L\nN1->N2 :e1\nN2->N3 :e1\nN3->N4 :e1\n"

        def match(path: str) -> str:
            return f"MATCH (N1)=[{path}]=>(?y) RETURN ?y"

        self.run_cases("mql", "data.qm", chain, [
            (match(":e1{3,3}"), [["N4"]]),
            (match(":e1{0,100}"), [["N1"], ["N2"], ["N3"], ["N4"]]),
            (match("(:e1{10,10}){90,90}"), []),
            (match("(:e1|:e2)*/:e1/(:e1|:e2){2,2}"), [["N4"]]),
        ], [
            (match(":e1{0,101}"), f"path repetition maximum 101 is out of range: {COUNT_LIMIT}"),
            (match("(:e1){101,101}"), f"path repetition minimum 101 is out of range: {COUNT_LIMIT}"),
            (match(":e1{3,1}"), "the minimum 3 of a path repetition is greater than its maximum 1"),
            (match("(:e1|^:e1){3,1}"), "the minimum 3 of a path repetition is greater than its maximum 1"),
            (match("(:e1{10,10}){91,91}"), BUDGET_LIMIT),
            (match("((:e1{30,30}){30,30}){30,30}"), BUDGET_LIMIT),
            (match("(:e1|:e2)*/:e1/(:e1|:e2){18,18}"), AUTOMATON_LIMIT),
        ])


if __name__ == "__main__":
    unittest.main()
