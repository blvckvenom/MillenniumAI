"""SPARQL EXISTS and NOT EXISTS evaluated inside an expression, against a real server."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

P = "<http://x/p>"
Q = "<http://x/q>"
S = [f"<http://x/s{i}>" for i in range(10)]

# p: s1 -> s2 -> s3 -> s4 -> s5. q: s1 -> s3, s3 -> s4, s2 -> s9. The rows of ?a p ?b are
# (s1, s2), (s2, s3), (s3, s4) and (s4, s5).
CHAIN_PQ = "".join(f"{S[i]} {P} {S[i + 1]} .\n" for i in range(1, 5)) + \
    "".join(f"{S[i]} {Q} {S[j]} .\n" for i, j in ((1, 3), (3, 4), (2, 9)))


def with_e(*values: str) -> list[list[str]]:
    """The four rows of ?a p ?b in CHAIN_PQ, in order, each with its value of ?e."""
    return [[S[i], S[i + 1], value] for i, value in zip(range(1, 5), values)]


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class ExistsExpressionTest(unittest.TestCase):
    def check_answers(self, triples: str, cases: list[tuple[str, list[list[str]]]]) -> None:
        """Runs every query of cases, in order, on one server over triples: each must give its
        rows, the server must stay up and its log must hold no sanitizer report."""
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.ttl"
        source.write_text(triples)
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            got = []
            for query, rows in cases:
                got.append((query, rows, server.query(query, timeout=30)))
                if not server.alive():
                    break
            alive = server.alive()
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, log[-2000:])
        self.assertEqual(len(got), len(cases))
        for query, rows, outcome in got:
            self.assertEqual((outcome.kind, outcome.rows), ("result", rows), (query, outcome))
        self.assertEqual(srv.scan_log(server.log_path), {k: 0 for k in srv.scan_log(server.log_path)})
        shutil.rmtree(root)

    # A MINUS copies the variables its parent fixed into the binding of its right side when it
    # begins, and its reset did not copy them again, so the right side kept the first row's
    # values. In a SELECT or ORDER BY expression the outer ?b is fixed for the pattern of the
    # EXISTS: every row after the first took the first row's MINUS, and (s2, s3) was true. A
    # MINUS on the right of a join or an OPTIONAL lost rows the same way.
    def test_minus_inside_exists_and_joins(self):
        minus = f"{{ ?b {P} ?c MINUS {{ ?b {Q} ?c }} }}"

        # j: n1 -> n2, n1 -> n3. k: n2 -> n7, n3 -> n7, n3 -> n8. r: n2 -> n7.
        J, K, R = "<http://x/j>", "<http://x/k>", "<http://x/r>"
        N = [f"<http://x/n{i}>" for i in range(9)]
        joins = "".join(f"{N[a]} {p} {N[b]} .\n"
                        for a, p, b in ((1, J, 2), (1, J, 3), (2, K, 7), (3, K, 7), (3, K, 8), (2, R, 7)))
        cases = [
            (f"SELECT ?a ?b (EXISTS {minus} AS ?e) WHERE {{ ?a {P} ?b }} ORDER BY ?a",
             with_e("true", "false", "true", "false")),
            (f"SELECT ?a ?b (NOT EXISTS {minus} AS ?e) WHERE {{ ?a {P} ?b }} ORDER BY ?a",
             with_e("false", "true", "false", "true")),
            (f"SELECT ?a ?b WHERE {{ ?a {P} ?b }} ORDER BY (EXISTS {minus}) ?a",
             [[S[2], S[3]], [S[4], S[5]], [S[1], S[2]], [S[3], S[4]]]),
            (f"SELECT ?b ?c ?d WHERE {{ ?b {J} ?c . {{ ?c {K} ?d MINUS {{ ?c {R} ?d }} }} }} ORDER BY ?d",
             [[N[1], N[3], N[7]], [N[1], N[3], N[8]]]),
            (f"SELECT ?b ?c ?d WHERE {{ ?b {J} ?c OPTIONAL {{ ?c {K} ?d MINUS {{ ?c {R} ?d }} }} }} "
             f"ORDER BY ?c ?d", [[N[1], N[2], ""], [N[1], N[3], N[7]], [N[1], N[3], N[8]]]),
        ]
        self.check_answers(CHAIN_PQ + joins, cases)


if __name__ == "__main__":
    unittest.main()
