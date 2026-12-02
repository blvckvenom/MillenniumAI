"""SPARQL and MQL paths whose operators nest over one another, against a real server."""
from __future__ import annotations

import itertools
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

# The chain the data holds: a path of length k from the first node ends at node k + 1.
CHAIN = 3


def lengths(operators: list[tuple[str, int, int | None]]) -> set[int]:
    """The lengths, up to CHAIN, of the paths of one edge that the operators accept, innermost
    first. A quantifier is (text, min, max) with max None for no maximum; *, + and ? are the
    quantifiers {0,}, {1,} and {0,1}."""
    accepted = {1}
    for _, low, high in operators:
        powers = [{0}]
        while len(powers) <= (high if high is not None else CHAIN):
            powers.append({a + b for a in powers[-1] for b in accepted if a + b <= CHAIN})
        accepted = set().union(*powers[low:])
    return accepted


SPARQL_OPERATORS = [("*", 0, None), ("+", 1, None), ("?", 0, 1), ("{2}", 2, 2), ("{1,2}", 1, 2)]
MQL_OPERATORS = [("*", 0, None), ("+", 1, None), ("?", 0, 1), ("{2,2}", 2, 2), ("{1,2}", 1, 2)]


def nestings(operators):
    """Every nesting of the operators two deep, and the deeper ones a star over a plus crashed."""
    cases = [list(pair) for pair in itertools.product(operators, repeat=2)]
    star, plus, optional = operators[0], operators[1], operators[2]
    cases += [[plus, star, star], [optional, plus, star], [plus, optional, star], [plus, star, optional]]
    return cases


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class PathNestingTest(unittest.TestCase):
    # A star simplifies its operand, and found no rule for a plus: the simplification called
    # itself again with the same plus, so a star over a plus, (p+)* or ((p?)+)*, recursed until
    # the worker's stack overflowed and the server died. Every nesting two deep, and those
    # deeper ones, must answer with the nodes its paths reach along the chain. So must a
    # sequence under a ? or a *: the automaton made the start state of the sequence final, and
    # a plus or a star at its beginning enters that state again after its first step, so
    # (p+/p+)? also reached the node one step away.
    def run_cases(self, endpoint: str, data_name: str, data: str, cases: list[tuple[str, set]]) -> None:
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
            got = []
            for query, expected in cases:
                got.append((query, expected, server.query(query, timeout=30)))
                if not server.alive():
                    break
            alive = server.alive()
        finally:
            server.stop()
        self.assertTrue(alive, got[-1])
        self.assertEqual(len(got), len(cases))
        for query, expected, outcome in got:
            self.assertEqual(outcome.kind, "result", (query, outcome))
            self.assertEqual({row[0] for row in outcome.rows}, expected, query)
        self.assertEqual(srv.scan_log(server.log_path), {k: 0 for k in srv.scan_log(server.log_path)})
        shutil.rmtree(root)

    def test_sparql(self):
        data = "".join(f"<http://x/s{i}> <http://x/p> <http://x/s{i + 1}> .\n" for i in range(1, CHAIN + 1))
        cases = []
        for operators in nestings(SPARQL_OPERATORS):
            path = "<http://x/p>"
            for text, _, _ in operators:
                path = f"({path}){text}"
            cases.append((f"SELECT ?o WHERE {{ <http://x/s1> {path} ?o }}",
                          {f"<http://x/s{1 + k}>" for k in lengths(operators)}))
        p = "<http://x/p>"
        for path, accepted in [(f"({p}+/{p}+)?", {0, 2, 3}), (f"({p}*/{p}/{p})?", {0, 2, 3}),
                               (f"({p}+/{p}+)*", {0, 2, 3}), (f"(({p}/{p})+/{p})?", {0, 3})]:
            cases.append((f"SELECT ?o WHERE {{ <http://x/s1> {path} ?o }}",
                          {f"<http://x/s{1 + k}>" for k in accepted}))
        self.run_cases("sparql", "data.ttl", data, cases)

    def test_mql(self):
        data = "".join(f"N{i} :L\n" for i in range(1, CHAIN + 2))
        data += "".join(f"N{i}->N{i + 1} :e1\n" for i in range(1, CHAIN + 1))
        cases = []
        for operators in nestings(MQL_OPERATORS):
            path = ":e1"
            for text, _, _ in operators:
                path = f"({path}){text}"
            cases.append((f"MATCH (N1)=[{path}]=>(?y) RETURN ?y", {f"N{1 + k}" for k in lengths(operators)}))
        for path, accepted in [("(:e1+/:e1+)?", {0, 2, 3}), ("(:e1*/:e1/:e1)?", {0, 2, 3}),
                               ("(:e1+/:e1+)*", {0, 2, 3}), ("((:e1/:e1)+/:e1)?", {0, 3})]:
            cases.append((f"MATCH (N1)=[{path}]=>(?y) RETURN ?y", {f"N{1 + k}" for k in accepted}))
        self.run_cases("mql", "data.qm", data, cases)


if __name__ == "__main__":
    unittest.main()
