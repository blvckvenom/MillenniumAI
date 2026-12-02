"""A GQL query that writes and fails while it runs, against a real server."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests/gql/test_suites/projection_advanced/projection_advanced.gql"

# CALL makes the query a write. graph_project creates adv_08, summing the parallel TRANSFER edges
# (0->1: 100 + 200 + 50, 1->2: 75 + 25), and LEFT gets -1 only once the projection exists: no
# folding can refuse it before the procedure has run.
FAILING_WRITE = ("CALL graph_project('adv_08', 'Person', 'TRANSFER', "
                 "{aggregation: 'SUM', relationshipProperties: ['amount']}) "
                 "YIELD graphName, nodeCount, relationshipCount "
                 "RETURN LEFT('abc', CASE WHEN nodeCount > 0 THEN -1 ELSE 1 END) AS v")
# Another projection that commits, written after the failed one.
OTHER_WRITE = ("CALL graph_project('adv_19', 'Person', 'TRANSFER', "
               "{aggregation: 'MAX', relationshipProperties: ['amount']}) "
               "YIELD graphName, nodeCount, relationshipCount RETURN graphName, nodeCount, relationshipCount")
EXISTS = "CALL graph_exists('adv_08') YIELD exists RETURN exists"
READ = "USE adv_08 MATCH (n)-[e]->(m) RETURN n, e.amount AS amount, m ORDER BY amount"
SUMS = [["_n1", "1.0E2", "_n2"], ["_n0", "3.5E2", "_n1"]]


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class GqlWriteFailureTest(unittest.TestCase):
    # A query that writes runs in an editable version scope, with its answer buffered so an error
    # can still replace it. An execution error or an interruption was logged and swallowed, and
    # the client got the buffered 200 with whatever rows were ready. Rolling the scope back does
    # not fix that: it undoes the versioned pages, such as the sums of a projection, but not the
    # procedure's own state, such as the registration of that projection, which then read values
    # that a later write had reused. So what the write changed is kept, as a write that ran to the
    # end, and the client gets the error.
    def test_a_write_that_fails_while_it_runs_is_answered_with_its_error_and_kept_whole(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        db = root / "db"
        srv.import_db(exe, DATA, db)
        server = srv.MdbServer(exe, db, root / "server1", env=srv.sanitizer_env())
        server.start()
        try:
            failed = server.query(FAILING_WRITE)
            exists = server.query(EXISTS)
            read = server.query(READ)
            other = server.query(OTHER_WRITE)
            read_after_other = server.query(READ)
            alive = server.alive()
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        restarted = srv.MdbServer(exe, db, root / "server2", env=srv.sanitizer_env())
        restarted.start()
        try:
            read_after_restart = restarted.query(READ)
        finally:
            restarted.stop()
        self.assertTrue(alive, log[-2000:])
        self.assertEqual((failed.kind, failed.http_status), ("error", 500), failed)
        self.assertIn("substring error", failed.body)
        self.assertEqual(exists.rows, [["true"]], exists)
        self.assertEqual(read.rows, SUMS, read)
        self.assertEqual(other.rows, [["adv_19", "4", "2"]], other)
        self.assertEqual(read_after_other.rows, SUMS, read_after_other)
        self.assertEqual(read_after_restart.rows, SUMS, read_after_restart)
        self.assertIn("what it changed is kept", log)
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
