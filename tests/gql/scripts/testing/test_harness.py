"""Tests for the GQL harness: a crash, a hang and a garbled answer are reported, not fatal."""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from testing import file_handler, options, query_execution, server_utils
from testing.options import CWD
from testing.types import (
    BadTest,
    ExecutionStats,
    QueryTest,
    QueryTransportException,
    RejectTest,
    ServerCrashedException,
    SurviveTest,
)

FAKE_SERVER = r"""
import socket, sys, time
mode, port = sys.argv[1], int(sys.argv[2])
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port))
s.listen(1)
print("ready", flush=True)
c, _ = s.accept()
c.recv(65536)
if mode == "die":
    sys.exit(3)
if mode == "hang":
    time.sleep(60)
if mode == "garbage":
    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nv\n\xff\xfe\n")
    c.close()
    time.sleep(60)
"""

# Stands in for bin/mdb: "import" creates the database directory, and "server"
# answers each query by its text. START and RECORD are prepended when the file
# is written: how the server starts, and where it records each start.
FAKE_MDB = r"""
import os, signal, socket, sys, time
from pathlib import Path

signal.alarm(120)  # never outlive a broken test

if sys.argv[1] == "import":
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    sys.exit(0)

with open(RECORD, "a", encoding="utf-8") as record:
    record.write(f"{os.getpid()} {os.environ.get('UBSAN_OPTIONS')}\n")
if START == "exit":
    sys.stderr.write("cannot open the database\n")
    sys.exit(7)
if START == "mute":
    time.sleep(60)
    sys.exit(0)

listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])))
listener.listen(8)
wedged = False
while True:
    c, _ = listener.accept()
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = c.recv(65536)
        if not chunk:
            break
        data += chunk
    if b"\r\n\r\n" not in data or wedged:  # the readiness check, or a server that stopped answering
        c.close()
        continue
    head, body = data.split(b"\r\n\r\n", 1)
    length = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
    while len(body) < length:
        body += c.recv(65536)
    query = body.decode().strip()
    if query == "CRASH":
        sys.stderr.buffer.write(b"runtime error: \xff\xfe\n")
        sys.stderr.flush()
        os._exit(1)
    if query == "HANG":
        sys.stderr.write("stuck in HANG\n")
        sys.stderr.flush()
        time.sleep(60)
    status = {"REJECT": 400, "FAIL": 500}.get(query, 200)
    payload = b"x\n1\n" if status == 200 else b"error"
    c.sendall(b"HTTP/1.1 %d X\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (status, len(payload), payload))
    c.close()
    wedged = query == "WEDGE"
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def scratch_dir(case: unittest.TestCase) -> Path:
    # Under CWD: the test kinds print their query relative to it.
    base = CWD / "tests/gql/tmp/harness-test"
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=base))
    case.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    return tmp


class FakeServer:
    def __init__(self, mode: str):
        self.port = free_port()
        self.process = subprocess.Popen(
            [sys.executable, "-c", FAKE_SERVER, mode, str(self.port)], stdout=subprocess.PIPE, text=True
        )
        assert self.process.stdout is not None
        assert self.process.stdout.readline().strip() == "ready"

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        assert self.process.stdout is not None
        self.process.stdout.close()


class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch_dir(self)
        self.query = self.tmp / "q.survive.mql"
        self.query.write_text("RETURN 1", encoding="utf-8")
        self.test = SurviveTest(query=self.query, data=self.tmp / "d.gql")

    def run_against(self, mode: str, timeout: float = 5.0, crash_wait: float = 5.0):
        fake = FakeServer(mode)
        self.addCleanup(fake.close)
        # The patches stay on until the test ends, so the returned call still
        # talks to the fake server and not to options.PORT.
        for name, value in (("PORT", fake.port), ("QUERY_TIMEOUT", timeout), ("CRASH_WAIT", crash_wait)):
            patcher = mock.patch.object(server_utils, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        stats = ExecutionStats("t")
        return fake, stats, lambda: server_utils.execute_query(fake.process, self.test, stats)

    def test_crash_before_answer_counts_as_crash(self):
        _, stats, call = self.run_against("die")
        with self.assertRaises(ServerCrashedException):
            call()
        self.assertEqual(stats.error, 1)

    def test_hang_is_a_transport_error(self):
        _, stats, call = self.run_against("hang", timeout=1.0, crash_wait=0.5)
        with self.assertRaises(QueryTransportException):
            call()
        self.assertEqual(stats.error, 0)

    def test_invalid_utf8_does_not_break_the_harness(self):
        _, _, call = self.run_against("garbage")
        body = call()
        self.assertIsInstance(body, str)
        self.assertIn("�", body)

    def test_suffixes_select_the_test_kind(self):
        suite = self.tmp / "suite_x"
        (suite / "queries").mkdir(parents=True)
        (suite / "suite_x.gql").write_text("N0 :L k:1\n", encoding="utf-8")
        for name in ("a.mql", "b.bad.mql", "c.survive.mql", "d.reject.mql"):
            (suite / "queries" / name).write_text("RETURN 1", encoding="utf-8")
        (suite / "queries" / "a.csv").write_text("1\n1\n", encoding="utf-8")
        with mock.patch.object(file_handler, "TEST_SUITE_DIR", self.tmp), mock.patch.object(
            file_handler, "TEST_SUITES", ["suite_x"]
        ):
            [ts] = file_handler.get_test_suites()
        kinds = {t.query.name: type(t) for t in ts.tests}
        self.assertEqual(
            kinds,
            {"a.mql": QueryTest, "b.bad.mql": BadTest, "c.survive.mql": SurviveTest, "d.reject.mql": RejectTest},
        )

    def test_ubsan_options_name_the_suppressions_only_when_they_exist(self):
        supp = self.tmp / "ubsan.supp"
        self.assertNotIn("suppressions=", server_utils.ubsan_options(supp))
        self.assertIn("halt_on_error=1", server_utils.ubsan_options(supp))
        supp.write_text("# no entries\n", encoding="utf-8")
        self.assertIn(f"suppressions={supp}", server_utils.ubsan_options(supp))


def kill_fake_servers(exe: Path, record: Path):
    """Kills the recorded fake servers that are still running, and nothing else."""
    if not record.is_file():
        return
    for line in record.read_text(encoding="utf-8").splitlines():
        pid = int(line.split()[0])
        try:
            if str(exe).encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
                os.kill(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


class ExecuteTestsTest(unittest.TestCase):
    """Whole runs of execute_tests over a fake mdb: every failure is counted and the run ends."""

    SUITE = "suite_run"

    def setUp(self):
        self.tmp = scratch_dir(self)
        self.suites = self.tmp / "suites"
        self.queries = self.suites / self.SUITE / "queries"
        self.queries.mkdir(parents=True)
        (self.suites / self.SUITE / f"{self.SUITE}.gql").write_text("N0 :L k:1\n", encoding="utf-8")

    def add_queries(self, queries: dict[str, str]):
        for name, text in queries.items():
            (self.queries / name).write_text(text, encoding="utf-8")
            if not name.endswith((".bad.mql", ".survive.mql", ".reject.mql")):
                (self.queries / name).with_suffix(".csv").write_text("x\n1\n", encoding="utf-8")

    def run_suite(self, start: str = "serve", limit: float = 30.0):
        """Runs the suite in a thread and returns (suite, outcome, output, starts)."""
        exe, record = self.tmp / "fake_mdb", self.tmp / "starts.txt"
        exe.write_text(f"#!{sys.executable}\nSTART = {start!r}\nRECORD = {str(record)!r}\n{FAKE_MDB}", encoding="utf-8")
        exe.chmod(0o755)
        self.addCleanup(kill_fake_servers, exe, record)

        patches = [
            mock.patch.object(file_handler, "TEST_SUITE_DIR", self.suites),
            mock.patch.object(file_handler, "TEST_SUITES", [self.SUITE]),
            mock.patch.object(query_execution, "TEST_SUITE_DIR", self.suites),
            mock.patch.object(server_utils, "TEST_SUITE_DIR", self.suites),
            mock.patch.object(server_utils, "TESTING_DBS_DIR", self.tmp / "dbs"),
            mock.patch.object(server_utils, "SERVER_LOGS_DIR", self.tmp / "logs"),
            mock.patch.object(server_utils, "PORT", free_port()),
            mock.patch.object(server_utils, "QUERY_TIMEOUT", 1.0),
            mock.patch.object(server_utils, "CRASH_WAIT", 0.5),
            mock.patch.object(server_utils, "STARTUP_TIMEOUT", 1.0),
            mock.patch.dict(options.LOGGING_LEVELS, {"SERVER_LOG": True}),
            mock.patch.dict(os.environ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("UBSAN_OPTIONS", None)

        [suite] = file_handler.get_test_suites()
        outcome: dict[str, object] = {}

        def run():
            try:
                outcome["stats"] = query_execution.execute_tests(executable=exe, test_suite=suite)
            except BaseException as exc:  # sys.exit included
                outcome["exception"] = exc

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(limit)
        self.assertFalse(thread.is_alive(), f"the run did not end within {limit} s:\n{output.getvalue()}")
        starts = record.read_text(encoding="utf-8").splitlines() if record.is_file() else []
        return suite, outcome, output.getvalue(), starts

    def test_crash_hang_wedge_and_reject_are_counted_and_the_run_goes_on(self):
        self.add_queries(
            {
                "a.mql": "RETURN 1",
                "b_crash.survive.mql": "CRASH",
                "c_hang.survive.mql": "HANG",
                "d_error.survive.mql": "FAIL",
                "e_wedge.survive.mql": "WEDGE",
                "z_after_restart.mql": "RETURN 1",
                "q.bad.mql": "REJECT",
                "r1.reject.mql": "REJECT",
                "r2.reject.mql": "FAIL",
                "r3.reject.mql": "RETURN 1",
            }
        )
        suite, outcome, output, starts = self.run_suite()

        self.assertEqual(
            [t.query.name for t in suite.tests],
            [
                "a.mql",
                "b_crash.survive.mql",
                "c_hang.survive.mql",
                "d_error.survive.mql",
                "e_wedge.survive.mql",
                "z_after_restart.mql",
                "q.bad.mql",
                "r1.reject.mql",
                "r2.reject.mql",
                "r3.reject.mql",
            ],
        )
        self.assertNotIn("exception", outcome, output)
        stats = outcome["stats"]
        # Correct: a, d_error (any answer), z_after_restart, q.bad, r1 (HTTP 400).
        # Errors: the crash, the hang, the wedge, r2 (HTTP 500) and r3 (a result).
        self.assertEqual((stats.correct, stats.error), (5, 5), output)
        crash = "b_crash.survive.mql suite_run.gql Server crashed"
        hang = "c_hang.survive.mql suite_run.gql No answer: TimeoutError"
        wedge = "e_wedge.survive.mql suite_run.gql Server stopped answering after the query"
        for message in (
            crash,
            hang,
            wedge,
            "r2.reject.mql suite_run.gql Expected HTTP 400 but got HTTP 500",
            "r3.reject.mql suite_run.gql Expected HTTP 400 but got a result",
            "runtime error: \ufffd\ufffd",  # the crash handler read the log despite the bad bytes
        ):
            self.assertIn(message, output)
        # The hang's own log is shown before the next failure, so the transport
        # handler printed it rather than a later crash handler.
        self.assertLess(output.index(hang), output.index("stuck in HANG"))
        self.assertLess(output.index("stuck in HANG"), output.index(wedge))
        # The first start and one restart after each of the crash, the hang and the wedge.
        self.assertEqual(len(starts), 4, starts)
        for start in starts:
            self.assertIn("halt_on_error=1", start)

    def test_server_that_exits_at_start_stops_the_run(self):
        self.add_queries({"a.mql": "RETURN 1"})
        _, outcome, output, _ = self.run_suite(start="exit")
        self.assertIsInstance(outcome.get("exception"), SystemExit, output)
        self.assertEqual(outcome["exception"].code, 1)
        self.assertIn("Server exited with code 7 before listening", output)
        self.assertIn("SERVER: cannot open the database", output)

    def test_server_that_never_listens_stops_the_run(self):
        self.add_queries({"a.mql": "RETURN 1"})
        _, outcome, output, starts = self.run_suite(start="mute")
        self.assertIsInstance(outcome.get("exception"), SystemExit, output)
        self.assertIn("was not listening", output)
        [start] = starts
        self.assertFalse(Path(f"/proc/{start.split()[0]}").exists(), "the server was left running")


if __name__ == "__main__":
    unittest.main()
