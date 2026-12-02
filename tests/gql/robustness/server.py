"""Starts MillenniumDB servers for robustness runs and classifies how each query ended.

Every server gets a free port, its own database directory, its own query log and small buffers,
so several can run at once and under ThreadSanitizer.
"""
from __future__ import annotations

import csv
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# The csv module refuses fields over 131072 characters, and a long string or list in an answer
# can pass that: the limit is lifted for the whole process so such an answer keeps its rows.
csv.field_size_limit(sys.maxsize)

SMALL_BUFFERS = [
    "--strings-dynamic", "64MB", "--strings-static", "64MB",
    "--tensors-dynamic", "64MB", "--tensors-static", "64MB",
    "--private-buffer", "256MB", "--versioned-buffer", "256MB",
]

# Lines in a server log that fail a robustness run.
FATAL_PATTERNS = {
    "terminate": "terminate called",
    "asan": "ERROR: AddressSanitizer",
    "ubsan": "runtime error:",
    "tsan": "WARNING: ThreadSanitizer",
    "fatal_signal": "FATAL SIGNAL",
    "trace": "> visit",
}


@dataclass
class Outcome:
    """How one query ended.

    header and rows None mean "not comparable", never "empty": there was no 200 answer, or its
    CSV did not parse, and then detail says so. An answer without rows has rows == [].
    """

    kind: str  # result, error, exec_error, crash, closed, timeout
    http_status: int | None = None
    header: list[str] | None = None
    rows: list[list[str]] | None = None
    body: str = ""
    q_end_status: str | None = None
    detail: str = ""

    def note(self, text: str) -> None:
        self.detail = f"{self.detail}; {text}" if self.detail else text


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def scan_log(path: Path) -> dict[str, int]:
    counts = {name: 0 for name in FATAL_PATTERNS}
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for name, pattern in FATAL_PATTERNS.items():
            if pattern in line:
                counts[name] += 1
    return counts


class QueryLogReader:
    """Reads the q_start and q_end records of one server process from its --query-log directory.

    Query ids start at 1 in every process, so the directory must hold a single process's
    segments: MdbServer gives every start a directory of its own. Segments are read from where
    the previous read stopped, because a long run writes thousands of records and the server
    removes old segments as it rolls over. A query's end is found through the q_start that
    carries its text, never as "the newest q_end": over HTTP the server writes the q_end before
    it closes the answer, but that order is not part of its interface, and a q_end written after
    the answer would be taken for the next query's.
    """

    def __init__(self, directory: Path):
        self.directory = directory
        self.offsets: dict[Path, int] = {}
        self.starts: dict[int, tuple[str, bool]] = {}
        self.ends: dict[int, dict] = {}
        self.max_id = -1

    def _poll(self) -> None:
        for path in sorted(self.directory.glob("*.jsonl")):
            start = self.offsets.get(path, 0)
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    data = f.read()
            except FileNotFoundError:
                continue  # a segment the server removed after listing
            end = data.rfind(b"\n")
            if end < 0:
                continue  # no complete line yet
            self.offsets[path] = start + end + 1
            # Lines are split on the byte the server ends them with: str.splitlines() also breaks
            # on U+0085, U+2028 and U+2029, which the server writes unescaped inside a text.
            for raw in data[:end].split(b"\n"):
                line = raw.decode("utf-8", errors="replace")
                if '"ev":"q_start"' not in line and '"ev":"q_end"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # A line that parses but is not a record with an integer id, or a q_start without
                # a text, is skipped, so a malformed record never stops the run. An integer id is
                # taken as written: one bogus large id would pin max_id, and every later query
                # would then lose its q_end.
                if not isinstance(record, dict) or type(record.get("id")) is not int:
                    continue
                rid = record["id"]
                if record.get("ev") == "q_start":
                    text = record.get("text")
                    if not isinstance(text, str):
                        continue
                    # A rolled segment repeats the q_start of running queries; the first one counts.
                    self.starts.setdefault(rid, (text, bool(record.get("text_cut"))))
                elif record.get("ev") == "q_end":
                    self.ends[rid] = record
                else:
                    continue
                self.max_id = max(self.max_id, rid)

    def last_id(self) -> int:
        self._poll()
        return self.max_id

    def _match(self, text: str, after_id: int) -> int | None:
        for rid in sorted(i for i in self.starts if i > after_id):
            logged, cut = self.starts[rid]
            if logged == text or (cut and text.startswith(logged)):
                return rid
        return None

    def wait_end_for(self, text: str, after_id: int, timeout: float = 3.0) -> dict | None:
        deadline = time.monotonic() + timeout
        while True:
            self._poll()
            rid = self._match(text, after_id)
            if rid is not None and rid in self.ends:
                return self.ends[rid]
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)


def _exited(process: subprocess.Popen | None, wait: float) -> bool:
    if process is None:
        return False
    try:
        process.wait(timeout=wait)
        return True
    except subprocess.TimeoutExpired:
        return False


# What each endpoint takes as the body of a query, and a query that answers on any database of its
# model, to tell when a server is ready.
ENDPOINTS = {
    "gql": ({"Accept": "text/csv"}, "RETURN 1"),
    "sparql": ({"Accept": "text/csv", "Content-Type": "application/sparql-query"},
               "SELECT ?s WHERE { ?s ?p ?o } LIMIT 1"),
    # The MQL session takes a query at any path but /cancel, /auth and /health.
    "mql": ({"Accept": "text/csv"}, "MATCH (?x) RETURN ?x LIMIT 1"),
}


def send_query(port: int, text: str, timeout: float, process: subprocess.Popen | None,
               qlog: QueryLogReader | None, crash_wait: float = 10.0, endpoint: str = "gql") -> Outcome:
    """Only GQL writes the query log, so for another endpoint qlog is None and an error after the
    200 header shows only in the server log."""
    before = qlog.last_id() if qlog is not None else -1
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", f"/{endpoint}", headers=ENDPOINTS[endpoint][0], body=text.encode("utf-8"))
        response = conn.getresponse()
        status = response.getcode()
        body = response.read().decode("utf-8", errors="replace")
    except socket.timeout as exc:
        return Outcome("timeout", detail=str(exc))
    except (OSError, http.client.HTTPException) as exc:
        kind = "crash" if _exited(process, crash_wait) else "closed"
        return Outcome(kind, detail=f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()

    if process is not None and process.poll() is not None:
        return Outcome("crash", http_status=status, body=body, detail="process exited after answering")
    if status != 200:
        return Outcome("error", http_status=status, body=body)

    outcome = Outcome("result", http_status=200, body=body)
    try:
        rows = list(csv.reader(io.StringIO(body)))
        outcome.header, outcome.rows = (rows[0], rows[1:]) if rows else ([], [])
    except csv.Error as exc:
        # An answer is still an answer when its CSV does not parse (a bare carriage return in a
        # field): the body is kept, and header and rows stay None, so it compares with nothing.
        outcome.note(f"answer not parseable as CSV, rows not comparable: {exc}")
    if qlog is not None:
        end = qlog.wait_end_for(text, before)
        if end is None:
            outcome.note("no q_end in the query log")
        else:
            outcome.q_end_status = end.get("status")
            if outcome.q_end_status != "ok":
                outcome.kind = "exec_error"
        # A server that dies tearing the query down, before the q_end, closes the answer as it
        # exits and can be reaped only a moment after the client read it; waiting for the q_end
        # covers that moment.
        if process is not None and process.poll() is not None:
            outcome.kind = "crash"
            outcome.note("process exited after answering")
    return outcome


# Reports of undefined behaviour that a known, justified cause makes harmless (the same file the
# GQL harness passes); it exists only while an entry is needed.
UBSAN_SUPPRESSIONS = Path(__file__).resolve().parents[1] / "scripts/ubsan.supp"


def sanitizer_env() -> dict[str, str]:
    """Environment for a Debug server in a robustness run: undefined behaviour stops it, and
    LeakSanitizer stays quiet at the SIGTERM that ends every run."""
    ubsan = "halt_on_error=1:print_stacktrace=1"
    if UBSAN_SUPPRESSIONS.is_file():
        ubsan += f":suppressions={UBSAN_SUPPRESSIONS}"
    return {"ASAN_OPTIONS": "detect_leaks=0", "UBSAN_OPTIONS": ubsan}


def import_db(executable: Path, gql_file: Path, db_dir: Path, prefix: list[str] | None = None) -> None:
    subprocess.run([*(prefix or []), str(executable), "import", str(gql_file), str(db_dir)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@dataclass
class MdbServer:
    executable: Path
    db_dir: Path
    work_dir: Path
    threads: int = 4
    timeout_s: int = 60
    env: dict[str, str] | None = None
    prefix: list[str] | None = None
    query_log: bool = True
    endpoint: str = "gql"
    port: int = 0
    process: subprocess.Popen | None = field(default=None, init=False)
    qlog: QueryLogReader | None = field(default=None, init=False)
    qlog_dir: Path | None = field(default=None, init=False)

    @property
    def log_path(self) -> Path:
        return self.work_dir / "server.log"

    def start(self, ready_timeout: float = 120.0) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        cmd = [*(self.prefix or []), str(self.executable), "server", str(self.db_dir),
               "-p", str(self.port), "-j", str(self.threads), "-t", str(self.timeout_s),
               "--browser", "false", *SMALL_BUFFERS]
        if self.query_log and self.endpoint == "gql":
            # Query ids restart at 1 in every process: each start logs to a new directory, so
            # the reader never compares ids of two processes.
            self.qlog_dir = self.work_dir / f"query-log-{time.time_ns()}"
            self.qlog_dir.mkdir(mode=0o700, parents=True)
            os.chmod(self.qlog_dir, 0o700)
            self.qlog = QueryLogReader(self.qlog_dir)
            cmd += ["--query-log", str(self.qlog_dir)]
        env = dict(os.environ)
        env.update(self.env or {})
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited on startup, see {self.log_path}")
            ready = ENDPOINTS[self.endpoint][1]
            if send_query(self.port, ready, 2.0, self.process, None, crash_wait=0.1,
                          endpoint=self.endpoint).kind == "result":
                return
            time.sleep(0.2)
        self.stop()  # the caller gets an exception, not a server it could stop later
        raise RuntimeError(f"server not ready after {ready_timeout} s, see {self.log_path}")

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def query(self, text: str, timeout: float = 60.0) -> Outcome:
        return send_query(self.port, text, timeout, self.process, self.qlog, endpoint=self.endpoint)

    def stop(self) -> int | None:
        if self.process is None:
            return None
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        return self.process.returncode

    def restart(self) -> None:
        self.stop()
        self.start()
