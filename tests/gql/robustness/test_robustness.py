"""Tests for the robustness driver, against fake servers that die, close, hang or answer."""
from __future__ import annotations

import http.client
import mmap
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import server as srv

FAKE = r"""
import socket, sys, time
mode, port = sys.argv[1], int(sys.argv[2])
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port))
s.listen(4)
print("ready", flush=True)
c, _ = s.accept()
# Read the whole request: http.client sends the body apart from the headers, and closing with
# unread bytes resets the connection, which can take away an answer the client already got.
data = b""
while True:
    head, sep, body = data.partition(b"\r\n\r\n")
    if sep and len(body) >= int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0]):
        break
    chunk = c.recv(65536)
    if not chunk:
        break  # the client gave up before sending everything
    data += chunk
if mode == "die":
    sys.exit(3)
if mode == "close":
    c.close()
    time.sleep(60)
if mode == "hang":
    time.sleep(60)
if mode == "ok":
    c.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nv\n1\n")
if mode == "bad":
    c.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnope")
c.close()
time.sleep(60)
"""


class Fake:
    def __init__(self, mode: str):
        self.port = srv.free_port()
        self.process = subprocess.Popen([sys.executable, "-c", FAKE, mode, str(self.port)], stdout=subprocess.PIPE, text=True)
        assert self.process.stdout is not None
        assert self.process.stdout.readline().strip() == "ready"

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdout.close()


class SendQueryTest(unittest.TestCase):
    def outcome(self, mode: str, timeout: float = 5.0) -> srv.Outcome:
        fake = Fake(mode)
        self.addCleanup(fake.close)
        return srv.send_query(fake.port, "RETURN 1", timeout, fake.process, None, crash_wait=2.0)

    def test_death_is_a_crash(self):
        self.assertEqual(self.outcome("die").kind, "crash")

    def test_closed_without_answer_while_alive(self):
        self.assertEqual(self.outcome("close").kind, "closed")

    def test_hang_is_a_timeout(self):
        self.assertEqual(self.outcome("hang", timeout=1.0).kind, "timeout")

    def test_result_is_parsed(self):
        o = self.outcome("ok")
        self.assertEqual((o.kind, o.header, o.rows), ("result", ["v"], [["1"]]))

    def test_http_400_is_an_error(self):
        o = self.outcome("bad")
        self.assertEqual((o.kind, o.http_status), ("error", 400))


# A stand-in for `mdb server`: logs a q_start with the query text, answers every POST with one
# row and only then appends the q_end to a segment of its --query-log directory. The real server
# writes the q_end before it closes the answer; the fake takes the harder order on purpose, so
# the reader cannot lean on either. Ids start at 1 in every process, as they do in
# src/misc/query_log.cc.
FAKE_MDB = r'''#!{python}
import http.server, json, os, sys
args = sys.argv[1:]
port = int(args[args.index("-p") + 1])
qlog = args[args.index("--query-log") + 1]
segment = os.path.join(qlog, f"mdb-fake-{os.getpid()}.0001.jsonl")
next_id = [1]


def log(record):
    with open(segment, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        text = self.rfile.read(int(self.headers["Content-Length"])).decode()
        rid = next_id[0]
        next_id[0] += 1
        log({"v": 1, "ev": "q_start", "id": rid, "text": text})
        body = b"v\n1\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        log({"v": 1, "ev": "q_end", "id": rid, "status": "query_error" if "FAIL" in text else "ok"})

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


class QueryLogAcrossRestartsTest(unittest.TestCase):
    def test_a_restarted_server_still_reports_execution_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exe = root / "fake-mdb"
            exe.write_text(FAKE_MDB.replace("{python}", sys.executable), encoding="utf-8")
            exe.chmod(0o755)
            server = srv.MdbServer(exe, root / "db", root / "work")
            server.start(ready_timeout=20)
            try:
                self.assertEqual(server.query("RETURN 1").q_end_status, "ok")
                server.restart()
                started = time.monotonic()
                outcome = server.query("FAIL")
                self.assertEqual((outcome.kind, outcome.q_end_status), ("exec_error", "query_error"))
                self.assertLess(time.monotonic() - started, 2.0)
            finally:
                server.stop()


class ScanLogTest(unittest.TestCase):
    def test_counts_fatal_patterns(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.log"
            p.write_text("> visitRoot\nterminate called after throwing\nWARNING: ThreadSanitizer: data race\n", encoding="utf-8")
            counts = srv.scan_log(p)
        self.assertEqual(counts["trace"], 1)
        self.assertEqual(counts["terminate"], 1)
        self.assertEqual(counts["tsan"], 1)
        self.assertEqual(counts["asan"], 0)


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests/gql/test_suites/crash_regressions/crash_regressions.gql"


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class LiteralSimplificationSwitchTest(unittest.TestCase):
    def test_switch_moves_a_constant_error_from_planning_to_execution(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        db = root / "db"
        srv.import_db(exe, DATA, db)
        failing = {}
        for name, env in (("on", {}), ("off", {"MDB_GQL_LITERAL_SIMPLIFICATION": "0"})):
            server = srv.MdbServer(exe, db, root / name, env={**srv.sanitizer_env(), **env})
            server.start()
            try:
                failing[name] = server.query("RETURN LEFT('abc', -1) AS v")
                folded = server.query("RETURN 1 + 2 AS v")
            finally:
                server.stop()
            log = server.log_path.read_text(encoding="utf-8", errors="replace")
            declared = "=true source=default" if name == "on" else "=false source=env"
            self.assertIn("[ABLATION] MDB_GQL_LITERAL_SIMPLIFICATION" + declared, log)
            self.assertEqual((folded.kind, folded.rows), ("result", [["3"]]))
        self.assertEqual((failing["on"].kind, failing["on"].http_status), ("error", 500))
        self.assertEqual(failing["off"].kind, "exec_error")


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class InvalidUtf8Test(unittest.TestCase):
    # The session decides whether a query writes before the query log's q_start, and that check
    # read the text as UTF-8 and threw: such a query got a 500 and left nothing in the log. It is a
    # malformed query, refused like any text that does not parse and logged like any query. The
    # bytes are sent raw, which the suite harness cannot do: it reads every query as UTF-8.
    QUERIES = [
        b"RETURN '\xff' AS x",
        b"CALL graph_exists('\xc3') YIELD exists RETURN exists",
        b"MATCH (n:R) RETURN n.k\x80",
    ]

    def test_refused_as_a_parse_error_and_logged(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        db = root / "db"
        srv.import_db(exe, DATA, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env())
        server.start()
        try:
            for raw in self.QUERIES:
                before = server.qlog.last_id()
                conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
                try:
                    conn.request("POST", "/gql", headers={"Accept": "text/csv"}, body=raw)
                    response = conn.getresponse()
                    status, body = response.getcode(), response.read().decode("utf-8", errors="replace")
                finally:
                    conn.close()
                self.assertEqual((status, "not valid UTF-8" in body), (400, True), (raw, body))
                # The log writes each byte that is not UTF-8 as U+FFFD, as this decoding does.
                end = server.qlog.wait_end_for(raw.decode("utf-8", errors="replace"), before)
                self.assertIsNotNone(end, f"no q_start and q_end for {raw!r}")
                self.assertEqual(end.get("status"), "parse_error", raw)
            self.assertEqual(server.query("RETURN 1 AS v").rows, [["1"]])
        finally:
            server.stop()
        shutil.rmtree(root)


# A user scope of 4 GB and no swap: a server that runs away there is killed instead of taking the
# memory of the machine.
MEMORY_CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0"]


def memory_cap_works() -> bool:
    try:
        return subprocess.run([*MEMORY_CAP, "true"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class WideDistinctTest(unittest.TestCase):
    # Rows of 255 to 509 values fill a bucket of the distinct hash each. A row that shares its low
    # hash bits with another splits their bucket once per shared bit, and each split can double
    # the directory, so 22,500 such rows took the server past 4 GB. The hash refuses a directory
    # past its budget; that happens while the query runs, after the 200 header, and the server
    # goes on.
    NODES = 300
    COLUMNS = 255

    def query(self, nodes: int) -> str:
        constants = ", ".join(f"{i} AS c{i}" for i in range(2, self.COLUMNS))
        return (f"MATCH (a:N),(b:N) WHERE a.k < {nodes} AND b.k < {nodes} "
                f"RETURN DISTINCT a.k AS c0, b.k AS c1, {constants}")

    def test_too_many_wide_rows_end_in_an_error_and_the_server_goes_on(self):
        if not memory_cap_works():
            self.skipTest("systemd-run makes no user scope here, and without a memory limit a "
                          "hash that grows without end would take the memory of the machine")
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        data = root / "nodes.gql"
        data.write_text("".join(f"N{i} :N k:{i}\n" for i in range(self.NODES)))
        db = root / "db"
        srv.import_db(exe, data, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), prefix=MEMORY_CAP)
        server.start()
        try:
            before = server.qlog.last_id()
            text = self.query(self.NODES)
            refused = server.query(text)
            end = server.qlog.wait_end_for(text, before) or {}
            alive = server.alive()
            # Rows as wide still answer while they are few.
            few = server.query(self.query(40)) if alive else None
        finally:
            server.stop()
        self.assertTrue(alive, refused)
        self.assertEqual((refused.kind, refused.http_status, refused.q_end_status),
                         ("exec_error", 200, "query_error"), refused)
        self.assertIn("DISTINCT over too many rows of 255 values", end.get("error") or "", end)
        self.assertEqual((few.kind, len(few.rows or [])), ("result", 40 * 40), few)
        shutil.rmtree(root)


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class SharedDistinctBudgetTest(unittest.TestCase):
    # Every DISTINCT operator and DISTINCT aggregate owns a hash directory until its plan is
    # destroyed. With a cap on each directory alone, eight COUNT(DISTINCT *) over 12,100 rows took
    # the server past 4 GB: each row is the 257 variables of the pattern and the eight results, 265
    # values, too wide for two rows to share a bucket. All the directories of the process share one
    # budget: the query ends in an error while it runs, after the 200 header, and gives back what it
    # held. Only GQL writes the query log, so the error is read from the server log.
    SUBJECTS = 150
    BINDS = " ".join(f"BIND({i} AS ?c{i})" for i in range(2, 255))
    REFUSED = "would take the directories of all running DISTINCTs past the 1024 MiB"

    def query(self, aggregates: int, keys: int) -> str:
        counts = " ".join(f"(COUNT(DISTINCT *) AS ?x{j})" for j in range(aggregates))
        return (f"SELECT {counts} WHERE {{ ?a <http://x/k> ?ka . ?b <http://x/k> ?kb . "
                f"FILTER(?ka < {keys} && ?kb < {keys}) {self.BINDS} }}")

    def test_many_wide_distinct_aggregates_end_in_an_error_and_the_server_goes_on(self):
        if not memory_cap_works():
            self.skipTest("systemd-run makes no user scope here, and without a memory limit the "
                          "directories that outgrow their budget would take the machine's memory")
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        data = root / "keys.ttl"
        data.write_text("".join(f"<http://x/s{i}> <http://x/k> {i} .\n" for i in range(self.SUBJECTS)))
        db = root / "db"
        srv.import_db(exe, data, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), prefix=MEMORY_CAP,
                               endpoint="sparql")
        server.start()
        try:
            # Twice, so that a charge a refusal failed to give back would add up.
            refused = [server.query(self.query(8, 110)) for _ in range(2)]
            alive = server.alive()
            # One aggregate over the same rows, which grows its directory as far as one of the eight
            # did and could not do so on what a leak left of the budget.
            one = server.query(self.query(1, 110)) if alive else None
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, refused)
        for outcome in refused:
            self.assertEqual((outcome.kind, outcome.http_status, outcome.rows), ("result", 200, []), outcome)
        errors = [line for line in log.splitlines() if self.REFUSED in line]
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("DISTINCT over too many rows of", errors[0])
        self.assertEqual((one.kind, one.rows), ("result", [["12100"]]), one)
        shutil.rmtree(root)


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class NumbersOutOfRangeTest(unittest.TestCase):
    # The parsers read the numbers of LIMIT, OFFSET, repetition counts and ids with std::stoull,
    # std::stoul, std::stoll and std::stoi, which throw std::out_of_range for a number too wide for
    # their type. That is not a QueryException: the SPARQL session let it leave the worker and the
    # server aborted, the MQL session closed the connection without an answer and the GQL one
    # answered 500. A number the clause cannot take is the client's error: HTTP 400 with a message
    # that names the clause, and the server answers the next query. The SPARQL suite has the
    # SPARQL cases as bad queries too; the MQL suite takes any status but 200 as the error a bad
    # query expects, so its cases are here.
    HUGE = "99999999999999999999999"
    MAX64 = "18446744073709551615"

    def check(self, endpoint: str, data_name: str, data: str, cases: list[tuple[str, str]],
              next_query: str, next_rows: list[list[str]]) -> None:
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
            outcomes = [(query, expected, server.query(query)) for query, expected in cases]
            alive = server.alive()
            after = server.query(next_query) if alive else None
        finally:
            server.stop()
        for query, expected, outcome in outcomes:
            self.assertEqual((outcome.kind, outcome.http_status), ("error", 400), (query, outcome))
            self.assertIn(expected, outcome.body, query)
        self.assertTrue(alive)
        self.assertEqual((after.kind, after.rows), ("result", next_rows), after)
        shutil.rmtree(root)

    def test_sparql(self):
        # A repetition count is also refused over 100, the most a path may repeat.
        h, range64, range_count = self.HUGE, f"from 0 to {self.MAX64}", "from 0 to 100"
        path = "?s <http://x/p>"
        self.check("sparql", "data.ttl",
                   "<http://x/s1> <http://x/k> 1 .\n<http://x/s1> <http://x/p> <http://x/s2> .\n", [
                       (f"SELECT ?s WHERE {{ ?s ?p ?o }} LIMIT {h}", f"LIMIT {h} is out of range"),
                       (f"SELECT ?s WHERE {{ ?s ?p ?o }} OFFSET {h}", f"OFFSET {h} is out of range"),
                       (f"SELECT ?s WHERE {{ {path}{{{h}}} ?o }}",
                        f"property path repetition count {h} is out of range: it must be a whole "
                        f"number {range_count}"),
                       (f"SELECT ?s WHERE {{ {path}{{0,{h}}} ?o }}", f"property path repetition maximum {h}"),
                       (f"SELECT ?s WHERE {{ {path}{{{h},}} ?o }}", f"property path repetition minimum {h}"),
                       (f"SELECT ?s WHERE {{ {path}{{,{h}}} ?o }}", f"property path repetition maximum {h}"),
                       # Fits the unsigned long of std::stoul and was cut to 0 in an unsigned.
                       (f"SELECT ?s WHERE {{ {path}{{4294967296}} ?o }}",
                        "property path repetition count 4294967296 is out of range"),
                   ], "SELECT ?s WHERE { ?s <http://x/k> 1 } LIMIT " + self.MAX64, [["<http://x/s1>"]])

    def test_mql(self):
        h = self.HUGE
        self.check("mql", "data.qm", "N1 :L k:1\nN2 :L k:2\nN1->N2 :e1\n", [
            (f"MATCH (?x)->(?y) RETURN ?x LIMIT {h}", f"LIMIT {h} is out of range"),
            (f"MATCH (?x)->(?y) RETURN * OFFSET {h}", f"OFFSET {h} is out of range"),
            (f"DESCRIBE LABELS LIMIT {h} N1", f"DESCRIBE LIMIT {h} is out of range"),
            (f"MATCH (N1)=[SHORTEST {h} ?p :e1*]=>(?y) RETURN ?p", f"SHORTEST {h} is out of range"),
            (f"MATCH (N1)=[:e1{{0,{h}}}]=>(?y) RETURN ?y", f"path repetition maximum {h}"),
            (f"MATCH (N1)=[(:e1){{{h},1}}]=>(?y) RETURN ?y", f"path repetition minimum {h}"),
            ("MATCH (N1)=[:e1{0,4294967296}]=>(?y) RETURN ?y", "path repetition maximum 4294967296"),
            (f"MATCH (_a{h})->(?y) RETURN ?y", f"anonymous node id {h} is out of range"),
            (f"MATCH (?x)-[_e{h}]->(?y) RETURN ?x", f"edge id {h} is out of range"),
            (f"MATCH (?x {{k: -{h}}}) RETURN ?x", f"integer -{h} is out of range"),
            (f"MATCH (?x) WHERE ?x.k == {h} RETURN ?x", f"integer {h} is out of range"),
        ], f"MATCH (?x :L {{k: 1}}) RETURN ?x LIMIT {self.MAX64}", [["N1"]])

    def test_gql(self):
        h = self.HUGE
        self.check("gql", "data.gql", "N1 :L k:1\nN2 :L k:2\nN1->N2 :E\n", [
            (f"MATCH (n:L) RETURN n.k AS k LIMIT {h}", f"LIMIT {h} is out of range"),
            (f"MATCH (n:L) RETURN n.k AS k OFFSET {h}", f"OFFSET {h} is out of range"),
            (f"MATCH (a)-[e]->{{{h}}}(b) RETURN a.k AS k", f"quantifier {h} is out of range"),
            (f"MATCH ANY {h} (a)-[e]->(b) RETURN a.k AS k", f"number of paths {h} is out of range"),
            ("RETURN 1e39 AS v", "float literal 1e39 is out of range"),
            ("MATCH (n:L) RETURN n.k AS k LIMIT $p", "a parameter as LIMIT"),
        ], f"MATCH (n:L) WHERE n.k = 1 RETURN n.k AS k LIMIT 0x{'F' * 16}", [["1"]])


OVERLAP_ASSERT = "an editable version scope opened while another write is open"


def contains_bytes(path: Path, text: str) -> bool:
    """Whether the file holds text, read once through a read-only map (a Debug mdb is ~1 GB)."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return m.find(text.encode()) != -1


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class ConcurrentWritesTest(unittest.TestCase):
    # Every CALL runs in an editable version scope, and a Debug server asserts that none opens
    # while another write is open. While the GQL session released its write lock before the
    # scope ended, eight clients hit that assertion after 26 to 11699 CALLs (four runs), so
    # 3000 per client find it almost always.
    CLIENTS = 8
    CALLS_PER_CLIENT = 3000

    @classmethod
    def setUpClass(cls):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        # assert() keeps its expression text in the binary only where it is compiled in. Its
        # absence does not say why: NDEBUG, or a binary built before the assertion existed.
        if not contains_bytes(exe, OVERLAP_ASSERT):
            raise unittest.SkipTest(
                f"the binary does not contain the assertion ({exe} lacks the text "
                f"{OVERLAP_ASSERT!r}): an overlap goes unreported there, so this test could not fail")

    def test_writes_never_share_a_version(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        db = root / "db"
        srv.import_db(exe, DATA, db)
        server = srv.MdbServer(exe, db, root / "server", threads=self.CLIENTS, env=srv.sanitizer_env(),
                               query_log=False)
        server.start()
        kinds: list[str] = []
        lock = threading.Lock()

        def client() -> None:
            for _ in range(self.CALLS_PER_CLIENT):
                outcome = server.query("CALL graph_exists('none') YIELD exists RETURN exists")
                with lock:
                    kinds.append(outcome.kind)
                if outcome.kind != "result":
                    return

        try:
            clients = [threading.Thread(target=client) for _ in range(self.CLIENTS)]
            for t in clients:
                t.start()
            for t in clients:
                t.join()
            alive = server.alive()
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        overlaps = [ln for ln in log.splitlines() if OVERLAP_ASSERT in ln]
        self.assertEqual(overlaps, [])
        self.assertTrue(alive)
        self.assertEqual({k: kinds.count(k) for k in set(kinds)},
                         {"result": self.CLIENTS * self.CALLS_PER_CLIENT})
        # Kept when an assertion above fails, for the server log; about 19 MB otherwise.
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
