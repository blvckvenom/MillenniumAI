"""Tests for what server.py and concurrency.py do with hostile input: a server that never gets
ready or dies after answering, a malformed query log, answers that are long, not CSV or not
UTF-8, and concurrent rounds where a worker fails."""
from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import concurrency
import server as srv

NEVER_READY = r'''#!{python}
import time
time.sleep(600)
'''

# Logs and answers like the stand-in of test_robustness.py, but on the text DIE it answers and
# then exits without a q_end, a moment later, the way a server that crashes while tearing the
# query down does: the client already holds the whole answer when the process goes.
DIES_AFTER_ANSWER = r'''#!{python}
import http.server, json, os, sys, time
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
        if text == "DIE":
            time.sleep(0.3)
            os._exit(9)
        log({"v": 1, "ev": "q_end", "id": rid, "status": "ok"})

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''

# A stand-in for `mdb server` under concurrency.py, which runs it without a query log: answers
# every query with one row or, when FAKE_MODE is 500, every query but RETURN 1 with a 500.
CONCURRENT = r'''#!{python}
import http.server, os, sys
args = sys.argv[1:]
port = int(args[args.index("-p") + 1])
mode = os.environ.get("FAKE_MODE", "ok")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        text = self.rfile.read(int(self.headers["Content-Length"])).decode()
        status, body = (500, b"fails") if mode == "500" and text != "RETURN 1" else (200, b"v\n1\n")
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def executable(root: Path, name: str, source: str) -> Path:
    exe = root / name
    exe.write_text(source.replace("{python}", sys.executable), encoding="utf-8")
    exe.chmod(0o755)
    return exe


def kill(process) -> None:
    if process is not None and process.poll() is None:
        process.kill()
        process.wait()


def answer_once(response: bytes) -> int:
    """Port of a one-shot server that reads one whole request and sends `response` raw."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve() -> None:
        c, _ = listener.accept()
        data = b""
        while True:
            head, sep, body = data.partition(b"\r\n\r\n")
            if sep and len(body) >= int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0]):
                break
            chunk = c.recv(65536)
            if not chunk:
                break
            data += chunk
        c.sendall(b"HTTP/1.1 200 OK\r\nConnection: keep-alive\r\n\r\n" + response)
        c.close()
        listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return listener.getsockname()[1]


class ServerLifecycleTest(unittest.TestCase):
    def test_a_server_that_never_gets_ready_is_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            server = srv.MdbServer(executable(root, "never", NEVER_READY), root / "db", root / "work")
            self.addCleanup(lambda: kill(server.process))  # alive here only if start() left it
            with self.assertRaises(RuntimeError):
                server.start(ready_timeout=1.0)
            self.assertIsNotNone(server.process.poll())

    def test_death_after_answering_is_a_crash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            server = srv.MdbServer(executable(root, "dies", DIES_AFTER_ANSWER), root / "db", root / "work")
            server.start(ready_timeout=20)
            try:
                self.assertEqual(server.query("RETURN 1").kind, "result")
                o = server.query("DIE")
                self.assertEqual((o.kind, o.rows), ("crash", [["1"]]), o.detail)
            finally:
                server.stop()


class QueryLogInputTest(unittest.TestCase):
    def reader(self, directory: Path, lines: list[str | bytes]) -> srv.QueryLogReader:
        raw = [x if isinstance(x, bytes) else x.encode("utf-8") for x in lines]
        (directory / "mdb-fake-1.0001.jsonl").write_bytes(b"\n".join(raw) + b"\n")
        return srv.QueryLogReader(directory)

    def test_malformed_records_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.reader(Path(d), [
                '[{"ev":"q_start"}]',
                '{"v":1,"ev":"q_start","id":"7","text":"Q"}',
                '{"v":1,"ev":"q_end","id":null,"status":"ok"}',
                '{"v":1,"ev":"q_start","id":true,"text":"Q"}',
                '{"v":1,"ev":"q_start","id":3,"text":7,"text_cut":true}',
                '{"v":1,"ev":"srv_ready","id":4,"x":{"ev":"q_end"}}',
                '{"v":1,"ev":"q_start","id":5,"text":"Q"}',
                '{"v":1,"ev":"q_end","id":5,"status":"query_error"}',
                b'\xff\xfe{"ev":"q_start"',
            ])
            end = r.wait_end_for("Q", -1, timeout=1.0)
            self.assertEqual((end or {}).get("status"), "query_error")
            self.assertEqual(r.last_id(), 5)

    def test_line_separators_inside_a_text_keep_the_record(self):
        # The server writes these characters unescaped inside a JSON string.
        for ch in ("\u0085", "\u2028", "\u2029"):
            with self.subTest(char=f"U+{ord(ch):04X}"), tempfile.TemporaryDirectory() as d:
                text = f"RETURN 'a{ch}b' AS v"
                records = [{"v": 1, "ev": "q_start", "id": 1, "text": text},
                           {"v": 1, "ev": "q_end", "id": 1, "status": "query_error", "text": text}]
                r = self.reader(Path(d), [json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in records])
                end = r.wait_end_for(text, -1, timeout=0.5)
                self.assertEqual((end or {}).get("status"), "query_error")


class AnswerInputTest(unittest.TestCase):
    def answer(self, response: bytes) -> srv.Outcome:
        return srv.send_query(answer_once(response), "RETURN 1", 5.0, None, None)

    def test_a_field_over_the_csv_default_limit_parses(self):
        o = self.answer(b"v\n" + b"x" * 200000 + b"\n")
        self.assertEqual((o.kind, o.header, o.rows), ("result", ["v"], [["x" * 200000]]))

    def test_a_bare_carriage_return_is_not_comparable(self):
        o = self.answer(b"v\na\rb\n")
        self.assertEqual((o.kind, o.header, o.rows), ("result", None, None))
        self.assertIn("not parseable", o.detail)
        self.assertEqual(o.body, "v\na\rb\n")

    def test_bytes_that_are_not_utf8_are_replaced(self):
        o = self.answer(b"v\n\xff\xfe\n")
        self.assertEqual((o.kind, o.rows), ("result", [["\ufffd\ufffd"]]))


class ConcurrencyRoundTest(unittest.TestCase):
    def run_round(self, mode: str) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            (out / "db").mkdir(parents=True)  # concurrency.py imports only into a missing db
            argv = ["--executable", str(executable(root, "fake", CONCURRENT)), "--rounds", "1",
                    "--threads", "2", "--out", str(out), "--env", f"FAKE_MODE={mode}"]
            with contextlib.redirect_stdout(io.StringIO()):
                code = concurrency.main(argv)
            return code, json.loads((out / "summary.json").read_text(encoding="utf-8"))

    def test_a_worker_that_raises_fails_the_round(self):
        real_query = srv.MdbServer.query

        def query(server, text, timeout=60.0):
            if text != "RETURN 1":
                raise RuntimeError("worker failed")
            return real_query(server, text, timeout)

        with mock.patch.object(srv.MdbServer, "query", query), \
                mock.patch.object(threading, "excepthook", lambda args: None):
            code, summary = self.run_round("ok")
        self.assertEqual((code, summary["rounds_completed"]), (1, 0))
        self.assertIn("round 0: ['', '']", summary["failures"][0])

    def test_an_http_500_fails_the_round(self):
        code, summary = self.run_round("500")
        self.assertEqual((code, summary["rounds_completed"]), (1, 0))
        self.assertIn("round 0: ['error', 'error']", summary["failures"][0])


if __name__ == "__main__":
    unittest.main()
