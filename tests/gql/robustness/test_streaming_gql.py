"""GQL queries over the streaming protocol (a WebSocket on the server's port), against a real
server."""
from __future__ import annotations

import base64
import os
import shutil
import socket
import struct
import tempfile
import time
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]

# Protocol::DataType, Protocol::RequestType and Protocol::ResponseType values.
NULL_, BOOL_FALSE, BOOL_TRUE, UINT8, UINT16, UINT32, UINT64, INT64, FLOAT, DOUBLE, DECIMAL, STRING = range(12)
NAMED_NODE, LIST, MAP = 15, 22, 23
QUERY = 0
SUCCESS, ERROR, RECORD, VARIABLES = range(4)


def decode(buf: bytes, pos: int):
    kind = buf[pos]
    pos += 1
    fixed = {UINT8: ">B", UINT16: ">H", UINT32: ">I", UINT64: ">Q", INT64: ">q", FLOAT: ">f", DOUBLE: ">d"}
    if kind == NULL_:
        return None, pos
    if kind in (BOOL_FALSE, BOOL_TRUE):
        return kind == BOOL_TRUE, pos
    if kind in fixed:
        size = struct.calcsize(fixed[kind])
        return struct.unpack(fixed[kind], buf[pos:pos + size])[0], pos + size
    if kind in (STRING, DECIMAL, NAMED_NODE):
        (size,) = struct.unpack(">I", buf[pos:pos + 4])
        return buf[pos + 4:pos + 4 + size].decode(), pos + 4 + size
    if kind in (LIST, MAP):
        (count,) = struct.unpack(">I", buf[pos:pos + 4])
        pos += 4
        items = []
        for _ in range(count if kind == LIST else 2 * count):
            item, pos = decode(buf, pos)
            items.append(item)
        return (items if kind == LIST else dict(zip(items[::2], items[1::2]))), pos
    raise ValueError(f"this client does not decode data type {kind}")


class Session:
    """One streaming session: the WebSocket handshake, then queries in masked binary frames and
    the server's chunked, typed messages back."""

    def __init__(self, port: int, timeout: float = 60.0):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                           f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
        self.received = b""
        while b"\r\n\r\n" not in self.received:
            self.received += self.recv()
        head, self.received = self.received.split(b"\r\n\r\n", 1)
        if not head.startswith(b"HTTP/1.1 101"):
            raise RuntimeError("handshake refused: " + head.decode(errors="replace"))
        # The bytes of the server's messages, taken out of the WebSocket frames.
        self.stream = b""

    def close(self) -> None:
        self.sock.close()

    def recv(self) -> bytes:
        data = self.sock.recv(65536)
        if not data:
            raise ConnectionError("the server closed the connection")
        return data

    def take_received(self, n: int) -> bytes:
        while len(self.received) < n:
            self.received += self.recv()
        out, self.received = self.received[:n], self.received[n:]
        return out

    def take_stream(self, n: int) -> bytes:
        while len(self.stream) < n:
            b0, b1 = self.take_received(2)
            size = b1 & 0x7F
            if size == 126:
                (size,) = struct.unpack(">H", self.take_received(2))
            elif size == 127:
                (size,) = struct.unpack(">Q", self.take_received(8))
            payload = self.take_received(size)
            opcode = b0 & 0x0F
            if opcode == 0x8:
                raise ConnectionError("the server closed the stream")
            if opcode in (0x0, 0x2):
                self.stream += payload
        out, self.stream = self.stream[:n], self.stream[n:]
        return out

    def send(self, payload: bytes) -> None:
        n = len(payload)
        if n < 126:
            header = bytes([0x82, 0x80 | n])
        else:
            header = bytes([0x82, 0x80 | 126]) + struct.pack(">H", n)
        mask = os.urandom(4)
        self.sock.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def message(self):
        # [2-byte size][chunk]... up to a chunk of size 0
        data = b""
        while True:
            (size,) = struct.unpack(">H", self.take_stream(2))
            if size == 0:
                return decode(data, 0)[0]
            data += self.take_stream(size)

    def query(self, text: str) -> dict:
        """The answer to one query: its variables, its records and how it ended."""
        q = text.encode()
        body = bytes([QUERY, STRING]) + struct.pack(">I", len(q)) + q + bytes([MAP]) + struct.pack(">I", 0)
        self.send(struct.pack(">H", len(body)) + body + b"\x00\x00")
        answer = {"variables": None, "records": []}
        while True:
            message = self.message()
            kind = message["type"]
            if kind == VARIABLES:
                answer["variables"] = message["payload"]["variables"]
            elif kind == RECORD:
                answer["records"].append(message["payload"])
            else:
                answer["end"] = "success" if kind == SUCCESS else "error"
                answer["payload"] = message["payload"]
                return answer


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class StreamingGQLTest(unittest.TestCase):
    # The streaming GQL handler built the plan before prepare(), which starts every query by
    # clearing the context the plan was built in: the variable names, the temporary values and
    # the projection of USE. Writing the variables of any RETURN then asked for a name the
    # context no longer held, and a Debug server aborted on its first streamed RETURN 1. The
    # plan is now built after prepare(), as over HTTP and for SPARQL and MQL. That also gives the
    # plan the query's own interruption flag: the one worker's flag is left raised by the
    # timeout of the HTTP query before, and must not stop the streamed ones.
    def test_queries_answer_over_a_websocket(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.gql"
        source.write_text(
            '0 :Person name:"Ana de las Mercedes Fuenzalida"\n'
            '1 :Person name:"Bea"\n'
            '2 :City name:"Santiago"\n'
            '0->1 :KNOWS\n'
            '0->2 :LIVES_IN\n'
        )
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="gql",
                               threads=1, timeout_s=2)
        long_text = "a string literal too long to fit in a value of its own"
        cases = [
            ("RETURN 1", ["1"], [[1]]),
            # A name longer than a string keeps inline, and a literal the parser stores among the
            # temporary values of the query.
            (f"RETURN '{long_text}' AS a_rather_long_column_name", ["a_rather_long_column_name"],
             [[long_text]]),
            ("MATCH (somebody_with_a_long_name:Person) RETURN somebody_with_a_long_name.name AS name "
             "ORDER BY name", ["name"], [["Ana de las Mercedes Fuenzalida"], ["Bea"]]),
            ("MATCH (a)-[:KNOWS]->(b) RETURN a.name AS a, b.name AS b", ["a", "b"],
             [["Ana de las Mercedes Fuenzalida", "Bea"]]),
            # The projection holds the two people only, the database the city too.
            ("USE people MATCH (n) RETURN count(*) AS total", ["total"], [[2]]),
            ("MATCH (n) RETURN count(*) AS total", ["total"], [[3]]),
        ]
        server.start()
        try:
            made = server.query("CALL graph_project('people', 'Person', 'KNOWS') "
                                "YIELD nodeCount RETURN nodeCount")
            server.query("RETURN 0")
            # Past the timeout of that query, which the timeout thread then marks interrupted.
            time.sleep(3)
            answers = []
            session = Session(server.port)
            try:
                # Twice on one session, and so on one worker, which keeps its context from one
                # query to the next.
                for _ in range(2):
                    for query, _, _ in cases:
                        try:
                            answers.append((query, session.query(query)))
                        except (OSError, ConnectionError) as e:
                            answers.append((query, f"{type(e).__name__}: {e}"))
                            break
            finally:
                session.close()
            alive = server.alive()
            after = server.query("RETURN 2") if alive else None
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertEqual((made.kind, made.rows), ("result", [["2"]]), made)
        self.assertTrue(alive, log[-3000:])
        self.assertEqual((after.kind, after.rows), ("result", [["2"]]), after)
        self.assertEqual(len(answers), 2 * len(cases), answers)
        for (query, answer), (_, variables, records) in zip(answers, cases + cases):
            self.assertIsInstance(answer, dict, (query, answer))
            self.assertEqual(answer["end"], "success", (query, answer))
            self.assertEqual(answer["variables"], variables, query)
            self.assertEqual(answer["records"], records, query)
        self.assertEqual(srv.scan_log(server.log_path), {k: 0 for k in srv.scan_log(server.log_path)})
        shutil.rmtree(root)

    # A query that writes needs a session allowed to write, which every session is on a server
    # without an admin user. A CALL without RETURN then reached the executor, which the streaming
    # GQL plan has only for RETURN, and the session called through a null pointer: a Release
    # server died of SIGSEGV. A plan without a streaming executor is now refused.
    def test_a_call_without_return_is_refused(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.gql"
        source.write_text('0 :Person name:"Ana"\n1 :Person name:"Bea"\n0->1 :KNOWS\n')
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="gql")
        server.start()
        try:
            answers = []
            for query in ("CALL graph_list()", "RETURN 1"):
                try:
                    session = Session(server.port)
                    try:
                        answers.append(session.query(query))
                    finally:
                        session.close()
                except (OSError, ConnectionError) as e:
                    answers.append(f"{type(e).__name__}: {e}")
            alive = server.alive()
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, log[-3000:])
        refused, after = answers
        self.assertIsInstance(refused, dict, refused)
        self.assertIsInstance(after, dict, after)
        self.assertEqual((refused["end"], refused["payload"]),
                         ("error", "this form of query cannot run over the streaming protocol"))
        self.assertEqual((after["end"], after["records"]), ("success", [[1]]), after)
        self.assertEqual(srv.scan_log(server.log_path), {k: 0 for k in srv.scan_log(server.log_path)})
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
