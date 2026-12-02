#!/bin/bash
# =============================================================================
# Over the streaming protocol, a GQL query that writes needs write permission.
#
# A query with a CALL statement or a PROJECT function, in any case, runs as an
# update, whichever procedure it calls, like over HTTP. Over the streaming
# protocol (a WebSocket on the server's port) an update also needs a session
# allowed to write: always on a server without an admin user, and only with
# the admin's credentials on one that has it.
#
# Only the refusal is checked. The refusal comes before the plan is built,
# and a CALL that does get past it, with the admin's credentials, is refused
# in turn unless it ends in RETURN: the GQL streaming path builds an executor
# for RETURN only.
#
# The client below speaks the protocol directly: the WebSocket handshake and
# frames, and the server's chunked, typed messages.
#
# Usage:
#   ./tests/gql/test_suites/write_scope/run_streaming_test.sh [build_dir]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="${1:-$PROJECT_DIR/build/Debug}"
MDB="$BUILD_DIR/bin/mdb"
PORT="${PORT:-19882}"
WORK=$(mktemp -d /tmp/mdb_test_write_scope_streaming_XXXXXX)
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT

if [ ! -x "$MDB" ]; then
    echo "ERROR: mdb binary not found at $MDB"
    exit 1
fi
if [ -n "$(ss -ltnH "sport = :$PORT" 2>/dev/null)" ]; then
    echo "ERROR: port $PORT is busy"
    exit 1
fi

cat >"$WORK/tiny.gql" <<'GQL'
0 :Person name:"Ana"
1 :Person name:"Bea"
0->1 :KNOWS
GQL
"$MDB" import "$WORK/tiny.gql" "$WORK/db" >"$WORK/import.log" 2>&1

"$MDB" server "$WORK/db" --port "$PORT" --browser false --admin-user admin --admin-password secret \
    >"$WORK/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 120); do
    if curl -s --max-time 2 -X POST "http://localhost:$PORT/gql" -H "Content-Type: text/plain" \
         --data-binary "RETURN 1" 2>/dev/null | grep -q 1; then
        break
    fi
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: server died"; cat "$WORK/server.log"; exit 1; }
    sleep 0.5
done

status=0
python3 -I - "$PORT" <<'PY' || status=1
import base64
import os
import socket
import struct
import sys

HOST = "127.0.0.1"
PORT = int(sys.argv[1])

# Protocol::DataType, Protocol::RequestType and Protocol::ResponseType
NULL_, BOOL_FALSE, BOOL_TRUE, UINT8, UINT16, UINT32, UINT64, INT64, FLOAT, DOUBLE, DECIMAL, STRING = range(12)
LIST, MAP = 22, 23
QUERY = 0
SUCCESS, ERROR = 0, 1


def decode(buf, pos):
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
    if kind in (STRING, DECIMAL):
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
    raise ValueError("this client does not decode data type %d" % kind)


class Session:
    def __init__(self):
        self.sock = socket.create_connection((HOST, PORT), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((
            "GET / HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (HOST, PORT, key)
        ).encode())
        self.received = b""
        while b"\r\n\r\n" not in self.received:
            self.received += self.recv()
        head, self.received = self.received.split(b"\r\n\r\n", 1)
        if not head.startswith(b"HTTP/1.1 101"):
            raise RuntimeError("handshake refused: " + head.decode(errors="replace"))
        # bytes of the server's messages, taken out of the WebSocket frames
        self.stream = b""

    def recv(self):
        data = self.sock.recv(65536)
        if not data:
            raise RuntimeError("the server closed the connection")
        return data

    def take_received(self, n):
        while len(self.received) < n:
            self.received += self.recv()
        out, self.received = self.received[:n], self.received[n:]
        return out

    def take_stream(self, n):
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
                raise RuntimeError("the server closed the stream")
            if opcode in (0x0, 0x2):
                self.stream += payload
        out, self.stream = self.stream[:n], self.stream[n:]
        return out

    def send(self, payload):
        # one masked binary frame, as a client must send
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
                value, _ = decode(data, 0)
                return value
            data += self.take_stream(size)

    def query(self, text):
        q = text.encode()
        body = bytes([QUERY, STRING]) + struct.pack(">I", len(q)) + q + bytes([MAP]) + struct.pack(">I", 0)
        self.send(struct.pack(">H", len(body)) + body + b"\x00\x00")
        while True:
            answer = self.message()
            if answer["type"] in (SUCCESS, ERROR):
                return answer


passed = failed = 0
for query in ("CALL graph_list()", "Call graph_list()", "cAlL graph_drop('nothing')"):
    try:
        answer = Session().query(query)
    except Exception as e:
        answer = repr(e)
    refused = isinstance(answer, dict) and answer["type"] == ERROR and "not authorized" in answer["payload"]
    print(("  PASS | " if refused else "  FAIL | ") + "refused without the admin's credentials: " + query)
    if not refused:
        print("         got: %r" % (answer,))
    passed += refused
    failed += not refused

print("\nPassed: %d, Failed: %d" % (passed, failed))
sys.exit(0 if failed == 0 else 1)
PY

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "  FAIL | the server stopped"
    tail -20 "$WORK/server.log"
    status=1
fi
exit $status
