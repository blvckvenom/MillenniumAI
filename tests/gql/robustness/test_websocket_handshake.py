"""WebSocket connections that fail, in the handshake or while an answer streams, against a real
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

# Unauthenticated upgrades the handshake refuses: no Sec-WebSocket-Key (400) and a version it
# does not speak (426).
REQUESTS = [
    b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n",
    b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
    b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 12\r\n\r\n",
]


def send_raw(port: int, payload: bytes, wait: float) -> bytes:
    """Sends payload and reads until the server closes or `wait` seconds pass without a byte."""
    data = b""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=wait) as s:
            s.sendall(payload)
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
    except socket.timeout:
        pass
    except OSError:
        pass  # refused or reset: a server that died, which the caller finds out
    return data


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class WebSocketHandshakeTest(unittest.TestCase):
    # The handshake answers a refused upgrade with an HTTP error. The dispatcher then closed the
    # stream with the close() that throws: it writes a close frame after that answer and waits for
    # the client's, which an HTTP client never sends, and the error it threw when the client hung
    # up left the worker and ended the process. Now the server closes the connection after the
    # answer, nothing escapes a handler, and the next query is answered.
    def test_a_refused_upgrade_is_answered_and_the_server_goes_on(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.ttl"
        source.write_text("<http://x/s1> <http://x/k> 1 .\n")
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            answers = []
            for request in REQUESTS:
                answers.append(send_raw(server.port, request, wait=3.0))
                # The crash came once the client hung up, an instant after the answer.
                time.sleep(0.5)
            alive = server.alive()
            after = server.query("SELECT ?s WHERE { ?s <http://x/k> 1 }") if alive else None
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, log[-2000:])
        for request, answer in zip(REQUESTS, answers):
            # An HTTP error status and nothing after its body: no close frame follows it.
            self.assertRegex(answer, rb"^HTTP/1\.1 4\d\d ", (request, answer))
            head, _, body = answer.partition(b"\r\n\r\n")
            length = int(next(line.split(b":")[1] for line in head.split(b"\r\n")
                              if line.lower().startswith(b"content-length:")))
            self.assertEqual(len(body), length, answer)
        self.assertEqual((after.kind, after.rows), ("result", [["<http://x/s1>"]]), after)
        self.assertNotIn("let an exception escape", log)
        self.assertEqual(srv.scan_log(server.log_path)["terminate"], 0)
        shutil.rmtree(root)


# Protocol::DataType and Protocol::RequestType values of a streaming query request.
STRING, MAP, QUERY = 11, 23, 0


def stream_query_and_reset(port: int, text: str) -> None:
    """Opens a streaming session, sends one query, reads the start of its answer and resets the
    connection, so the server's next writes fail."""
    with socket.create_connection(("127.0.0.1", port), timeout=30) as s:
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall((f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                   f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
                  .encode())
        got = b""
        while b"\r\n\r\n" not in got:
            chunk = s.recv(65536)
            if not chunk:
                raise RuntimeError("the server closed the connection during the handshake")
            got += chunk
        if not got.startswith(b"HTTP/1.1 101"):
            raise RuntimeError(f"handshake refused: {got[:80]!r}")
        q = text.encode()
        body = bytes([QUERY, STRING]) + struct.pack(">I", len(q)) + q + bytes([MAP]) + struct.pack(">I", 0)
        payload = struct.pack(">H", len(body)) + body + b"\x00\x00"
        # One masked binary frame, as a client must send.
        if len(payload) < 126:
            header = bytes([0x82, 0x80 | len(payload)])
        else:
            header = bytes([0x82, 0x80 | 126]) + struct.pack(">H", len(payload))
        mask = os.urandom(4)
        s.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
        s.recv(4096)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class WebSocketWriteFailureTest(unittest.TestCase):
    # When a write of a streamed answer failed, the session closed the stream with the close()
    # that throws: it sends a close frame, which fails as well on that connection, and its error
    # replaced the ConnectionException that tells the request handlers the client is gone. The
    # handlers then took it for an error of the query and the session for an uncaught exception.
    # Now the close reports its error instead of throwing, and the connection error is what ends
    # the query.
    def test_a_client_that_resets_while_an_answer_streams_ends_it_as_a_connection_error(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        base = ROOT / "tests/gql/tmp/robustness"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base))
        source = root / "data.ttl"
        # Enough rows that the answer outgrows the socket buffers and the server writes after
        # the reset.
        source.write_text("".join(
            f'<http://x/s{i}> <http://x/p> "value number {i} of a long enough literal" .\n'
            for i in range(60000)))
        db = root / "db"
        srv.import_db(exe, source, db)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            for _ in range(2):
                stream_query_and_reset(server.port, "SELECT * WHERE { ?s ?p ?o }")
                time.sleep(2)
            alive = server.alive()
            after = server.query("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }") if alive else None
        finally:
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertTrue(alive, log[-2000:])
        self.assertEqual((after.kind, after.rows), ("result", [["60000"]]), after)
        self.assertNotIn("Uncaught exception", log)
        self.assertEqual(log.count("Connection exception: StreamingWebSocketSession write error"), 2,
                         log[-2000:])
        self.assertNotIn("let an exception escape", log)
        self.assertEqual(srv.scan_log(server.log_path)["terminate"], 0)
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
