#!/bin/bash
# =============================================================================
# A GQL query that writes runs in an editable scope under the write mutex.
#
# The HTTP session decides that a query writes when it has a CALL statement or
# a PROJECT function, in any case, since the lexer that runs the query ignores
# case. A query that writes takes the server's write mutex and an editable
# version scope; any other query runs read-only, concurrently with the rest.
# The server's query log records both facts for every query: "edit" and, only
# for queries that waited for the write mutex, "wait_ms".
#
# Usage:
#   ./tests/gql/test_suites/write_scope/run_test.sh [build_dir]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="${1:-$PROJECT_DIR/build/Debug}"
MDB="$BUILD_DIR/bin/mdb"
PORT="${PORT:-19881}"
WORK=$(mktemp -d /tmp/mdb_test_write_scope_XXXXXX)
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
1 :Recall name:"call me"
2 :Person name:"project"
0->1 :KNOWS
1->2 :KNOWS
0->2 :KNOWS
GQL
"$MDB" import "$WORK/tiny.gql" "$WORK/db" >"$WORK/import.log" 2>&1

"$MDB" server "$WORK/db" --port "$PORT" --browser false --query-log "$WORK/qlog" >"$WORK/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 120); do
    if curl -s --max-time 2 -X POST "http://localhost:$PORT/gql" -H "Content-Type: text/plain" \
         --data-binary "RETURN 1" 2>/dev/null | grep -q 1; then
        break
    fi
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: server died"; cat "$WORK/server.log"; exit 1; }
    sleep 0.5
done

QUERIES=(
    "CALL graph_list() YIELD graphName RETURN graphName"
    "Call graph_list() YIELD graphName RETURN graphName"
    "cAlL graph_project('p_mixed', 'Person', 'KNOWS')"
    "USE p_mixed MATCH (n) RETURN count(n) AS c"
    "MATCH (n:Recall) RETURN n.name"
    "MATCH (n) WHERE n.name = 'project' RETURN count(n) AS c"
    "Call graph_drop('p_mixed')"
)
for q in "${QUERIES[@]}"; do
    curl -s --max-time 120 -X POST "http://localhost:$PORT/gql" -H "Content-Type: text/plain" \
         --data-binary "$q" >>"$WORK/answers.txt" 2>&1 || true
    printf '\n' >>"$WORK/answers.txt"
done

kill -TERM "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""

python3 -I - "$WORK/qlog" <<'PY'
import json, os, sys

ql = sys.argv[1]
ends = []
for root, _, files in os.walk(ql):
    for name in sorted(files):
        if name.endswith(".jsonl"):
            with open(os.path.join(root, name), encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    if record.get("ev") == "q_end":
                        ends.append(record)

def end_of(text):
    found = [e for e in ends if e["text"] == text]
    return found[0] if len(found) == 1 else None

passed = failed = 0
def check(description, condition):
    global passed, failed
    print(("  PASS | " if condition else "  FAIL | ") + description)
    if condition:
        passed += 1
    else:
        failed += 1

def writes(text):
    e = end_of(text)
    check("editable, after the write mutex, ok: " + text,
          e is not None and e["edit"] is True and isinstance(e.get("wait_ms"), float) and e["status"] == "ok")

def reads(text, rows=None):
    e = end_of(text)
    check("read-only, without the write mutex, ok: " + text,
          e is not None and e["edit"] is False and e.get("wait_ms") is None and e["status"] == "ok"
          and (rows is None or e["rows"] == rows))

writes("CALL graph_list() YIELD graphName RETURN graphName")
writes("Call graph_list() YIELD graphName RETURN graphName")
writes("cAlL graph_project('p_mixed', 'Person', 'KNOWS')")
reads("USE p_mixed MATCH (n) RETURN count(n) AS c", rows=1)
reads("MATCH (n:Recall) RETURN n.name", rows=1)
reads("MATCH (n) WHERE n.name = 'project' RETURN count(n) AS c", rows=1)
writes("Call graph_drop('p_mixed')")

print("\nPassed: %d, Failed: %d" % (passed, failed))
sys.exit(0 if failed == 0 else 1)
PY
