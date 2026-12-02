"""Limits on distributing SPARQL UNIONs while the plan is rewritten, against a real server."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

UNION_LIMIT = "distributing the UNIONs of this query would make more than 4096 branches"
UNION_COPY_LIMIT = "copying paths into the branches of UNIONs would take this query past 1000 path steps"
CLAUSE_COPY_LIMIT = ("copying paths into the clauses of a filter in conjunctive form would take this query "
                     "past 1000 path steps")

P = "<http://x/p>"
Q = "<http://x/q>"
S1 = "<http://x/s1>"


def union_groups(first: int, count: int, var: str = "y") -> str:
    """count UNIONs of two branches, each joined with the next: ?y<first> to ?y<first + count>."""
    return " . ".join(f"{{ ?{var}{i} {P} ?{var}{i + 1} }} UNION {{ ?{var}{i} {Q} ?{var}{i + 1} }}"
                      for i in range(first, first + count))


def wide_union(branches: int) -> str:
    """One UNION of `branches` branches written out, each with a predicate of its own."""
    return " UNION ".join(f"{{ ?a <http://x/p{i}> ?b }}" for i in range(branches))


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class UnionDistributionTest(unittest.TestCase):
    # The rewriting distributes a join, an OPTIONAL or a MINUS over a UNION, giving every branch
    # its own copy of the other side, so k joined UNIONs of two branches end as 2^k branches: 16
    # of them held a Debug worker 159 s and took 3.7 GB. A query may make 4096 branches in all,
    # and every copy of a path that a distribution makes is charged to the budget of path
    # repetitions: before, a path at the edge of that budget joined with 4 UNIONs was copied
    # into all 16 branches. A FILTER over a UNION, copied into every branch, and the side of a
    # disjunction that the conjunctive form copies are charged the same way.
    def test_sparql(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.ttl"
        source.write_text(f"{S1} {P} <http://x/s2> .\n<http://x/s2> {P} <http://x/s3> .\n"
                          f"<http://x/s3> {P} <http://x/s4> .\n<http://x/s2> {Q} <http://x/s5> .\n")
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql")

        answered = [
            (f"SELECT ?y0 ?y1 ?y2 ?y3 WHERE {{ ?y0 {P} ?y1 . {union_groups(1, 2)} }}",
             [["<http://x/s1>", "<http://x/s2>", "<http://x/s3>", "<http://x/s4>"]]),
            (f"SELECT ?x ?y WHERE {{ {S1} {P}/{P} ?x . {{ ?x {P} ?y }} UNION {{ ?x {Q} ?y }} }}",
             [["<http://x/s3>", "<http://x/s4>"]]),
            (f"SELECT ?a ?b ?c WHERE {{ {{ ?a {P} ?b }} UNION {{ ?a {Q} ?b }} "
             f"OPTIONAL {{ ?b {P}/{P} ?c }} }} ORDER BY ?a ?b",
             [["<http://x/s1>", "<http://x/s2>", "<http://x/s4>"], ["<http://x/s2>", "<http://x/s3>", ""],
              ["<http://x/s2>", "<http://x/s5>", ""], ["<http://x/s3>", "<http://x/s4>", ""]]),
        ]
        answered += [
            # A filter goes into every branch of the UNION it filters; short paths fit.
            (f"SELECT ?a ?b WHERE {{ {{ ?a {P} ?b }} UNION {{ ?a {Q} ?b }} "
             f"FILTER EXISTS {{ ?b {P}/{P} ?c }} }}", [["<http://x/s1>", "<http://x/s2>"]]),
        ]
        refused = [
            # 2^16 branches.
            (f"SELECT * WHERE {{ ?y0 {P} ?y1 . {union_groups(1, 16)} }} LIMIT 1", UNION_LIMIT),
            # The path spends 1000 steps of the budget, and every branch after the first would
            # copy its 900 triples.
            (f"SELECT * WHERE {{ {S1} ({P}{{10}}){{90}} ?y0 . {union_groups(0, 4)} }} LIMIT 1",
             UNION_COPY_LIMIT),
            (f"SELECT * WHERE {{ {{ ?a {P} ?b }} UNION {{ ?a {Q} ?b }} "
             f"OPTIONAL {{ ?b ({P}{{10}}){{90}} ?c }} }}", UNION_COPY_LIMIT),
            (f"SELECT * WHERE {{ {{ ?a {P} ?b }} UNION {{ ?a {Q} ?b }} "
             f"MINUS {{ ?b ({P}{{10}}){{90}} ?c }} }}", UNION_COPY_LIMIT),
            # A sequence written out by hand is copied as well; 1001 steps fit only once.
            (f"SELECT * WHERE {{ {S1} {'/'.join([P] * 1001)} ?x . "
             f"{{ ?x {P} ?y }} UNION {{ ?x {Q} ?y }} }}", UNION_COPY_LIMIT),
            # A filter copied into each branch: its path, and its branches. Filtering 40,000
            # branches with this filter was killed for memory in 12 s under 4 GB, and 20,000 took
            # 3.8 GB; reading 40,000 branches alone takes the Debug server about 6 s.
            (f"SELECT * WHERE {{ {{ ?a {P} ?b }} UNION {{ ?a {Q} ?b }} "
             f"FILTER EXISTS {{ ?b ({P}{{10}}){{90}} ?c }} }}", UNION_COPY_LIMIT),
            (f"SELECT * WHERE {{ {wide_union(10000)} FILTER EXISTS {{ ?b ({P}{{10}}){{90}} ?c }} }}",
             UNION_LIMIT),
            (f"SELECT * WHERE {{ {wide_union(5000)} FILTER(?b != {S1}) }}", UNION_LIMIT),
            # E1 OR (E2 AND E3) becomes (E1 OR E2) AND (E1 OR E3), with a copy of E1.
            (f"SELECT * WHERE {{ ?a {P} ?b FILTER(EXISTS {{ ?b ({P}{{10}}){{90}} ?c }} "
             f"|| (?a = {S1} && ?b = <http://x/s2>)) }}", CLAUSE_COPY_LIMIT),
        ]
        server.start()
        try:
            got_answered = [(query, rows, server.query(query)) for query, rows in answered]
            got_refused = []
            for query, expected in refused:
                start = time.monotonic()
                outcome = server.query(query, timeout=30)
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
            self.assertLess(seconds, 5, query)
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
