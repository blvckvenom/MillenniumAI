"""The timeout of a query bounds the building of its plan too, against a real server."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

TIMEOUT_S = 2
# The timeout thread looks at the workers once a second, and the work between two checks of the
# flag takes longer in a Debug build: an interruption arrives a few seconds after the timeout.
ANSWERED_WITHIN_S = TIMEOUT_S + 6


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class PlanInterruptionTest(unittest.TestCase):
    # Each query below spends its time building the plan, in a phase that did not check the
    # interruption flag. With a timeout of 2 s a Debug server answered the filter after 63 s and
    # the 400 SPARQL patterns after 85 s, and took more than 30 s on the optional steps and on the
    # 400 MQL patterns. Now each answers 408 a moment after the timeout, and the server goes on
    # answering.
    def run_cases(self, endpoint: str, data_name: str, data: str, slow: list[tuple[str, str]],
                  answered: list[tuple[str, list]], bounded: list[tuple[str, str]] = ()) -> None:
        """Each slow query must answer 408 a moment after the timeout, each answered query its
        rows within the same time, and each bounded query either, within the same time."""
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / data_name
        source.write_text(data)
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint=endpoint,
                               timeout_s=TIMEOUT_S)
        server.start()
        try:
            got = []
            for phase, query in slow:
                start = time.monotonic()
                outcome = server.query(query, timeout=30)
                got.append((phase, outcome, time.monotonic() - start))
            got_answered = []
            for query, rows in answered:
                start = time.monotonic()
                outcome = server.query(query, timeout=30)
                got_answered.append((query, rows, outcome, time.monotonic() - start))
            got_bounded = []
            for phase, query in bounded:
                start = time.monotonic()
                outcome = server.query(query, timeout=60)
                got_bounded.append((phase, outcome, time.monotonic() - start))
            alive = server.alive()
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, log[-2000:])
        for phase, outcome, seconds in got:
            self.assertEqual((outcome.kind, outcome.http_status), ("error", 408), (phase, outcome))
            self.assertLess(seconds, ANSWERED_WITHIN_S, phase)
        for query, rows, outcome, seconds in got_answered:
            self.assertEqual((outcome.kind, outcome.rows), ("result", rows), (query[:80], outcome))
            self.assertLess(seconds, ANSWERED_WITHIN_S, query[:80])
        for phase, outcome, seconds in got_bounded:
            self.assertIn((outcome.kind, outcome.http_status), [("result", 200), ("error", 408)],
                          (phase, outcome))
            self.assertLess(seconds, ANSWERED_WITHIN_S, phase)
        interrupted = log.count("interrupted while building the plan")
        self.assertTrue(len(slow) <= interrupted <= len(slow) + len(bounded), log[-2000:])
        self.assertEqual(sum(srv.scan_log(server.log_path).values()), 0)
        shutil.rmtree(root)

    def test_sparql(self):
        p = "<http://x/p>"
        chain = "".join(f"<http://x/s{i}> {p} <http://x/s{i + 1}> .\n" for i in range(1, 4))
        # The rewriting into a conjunction of disjunctions makes 2^18 of them.
        ors = " || ".join(f"(?a = {i} && ?b = {i})" for i in range(18))
        # No two patterns share a variable, so the join order is chosen greedily, and every
        # candidate of every step copies the plan built so far.
        patterns = " . ".join(f"?a{i} {p} ?b{i}" for i in range(400))
        self.run_cases("sparql", "data.ttl", chain, [
            ("rewriting", f"SELECT * WHERE {{ ?a {p} ?b FILTER({ors}) }}"),
            ("join order", f"SELECT * WHERE {{ {patterns} }} LIMIT 1"),
        ], [
            (f"SELECT ?o WHERE {{ <http://x/s1> {p} ?o }}", [["<http://x/s2>"]]),
        ])

    def test_mql(self):
        chain = "N1 :L\nN2 :L\nN3 :L\nN4 :L\nN1->N2 :e1\nN2->N3 :e1\nN3->N4 :e1\n"
        # Every optional step can be skipped, so the epsilon closure of a state of the automaton
        # holds every state after it.
        optional_steps = "/".join([":e1?"] * 1000)
        patterns = ", ".join(f"(?a{i})-[:e1]->(?b{i})" for i in range(400))
        # The start state of the automaton of 1000 alternatives has an epsilon transition to each.
        # Removing them added the transitions of its closure once for every one of those epsilon
        # transitions, each looked for among those the state already had: cubic in the
        # alternatives, all within one state, where no check of the flag can stop it. A Debug
        # server spent 11 s on each of the two automata of the path; now it answers in a second.
        same_alternatives = "|".join([":e1"] * 1000)
        # With 3000 alternatives of distinct types the start state of the DFA reaches 3000 sets,
        # and looking each up and adding it took 32 s in Debug within the expansion of that one
        # state, where the flag was checked only before.
        distinct_alternatives = "|".join(f":x{i}" for i in range(3000))
        self.run_cases("mql", "data.qm", chain, [
            ("automaton", f"MATCH (N1)=[{optional_steps}]=>(?y) RETURN ?y"),
            ("join order", f"MATCH {patterns} RETURN * LIMIT 1"),
        ], [
            ("MATCH (N1)-[:e1]->(?y) RETURN ?y", [["N2"]]),
            (f"MATCH (N1)=[({same_alternatives})]=>(?y) RETURN ?y", [["N2"]]),
        ], [
            ("subset construction", f"MATCH (N1)=[({distinct_alternatives})]=>(?y) RETURN ?y"),
        ])


if __name__ == "__main__":
    unittest.main()
