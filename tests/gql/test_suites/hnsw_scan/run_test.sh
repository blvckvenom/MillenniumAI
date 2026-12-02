#!/bin/bash
# =============================================================================
# gnn_hnsw_scan: the lazy HNSW stream under a graph pattern, on Cora
#
# Builds Cora with learned embeddings written back as a node property, an HNSW
# index over them, and then checks:
#   1. The stream yields distinct nodes nearest first (the order is approximate
#      across batches, as the search is), reaches nearly every indexed node,
#      and its first rows are gnn_hnsw_search's top-k and brute force's.
#   2. With a selective pattern and LIMIT k, the query returns exactly the
#      first k nodes of the stream that satisfy the pattern, and those are the
#      k nearest satisfying nodes found by brute force over every node.
#   3. With a loose pattern and LIMIT k, the stream stops early: the plan
#      statistics in the server's debug log show the procedure produced as
#      many rows as the rank of the last one returned, far fewer than N.
#
# Usage:
#   ./tests/gql/test_suites/hnsw_scan/run_test.sh [build_dir]
#
# Requirements: a build with ENABLE_GNN=ON, Cora in data/example/gql/cora/
# (or in MDB_CORA_DIR).
# =============================================================================
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="${1:-$PROJECT_DIR/build/Debug}"
MDB="$BUILD_DIR/bin/mdb"
PORT="${MDB_TEST_PORT:-19881}"
WORK_DIR=$(mktemp -d "/tmp/mdb_test_hnsw_scan_${$}_XXXXXX")
DB_DIR="$WORK_DIR/db"
SERVER_LOG="$WORK_DIR/server.log"
N=2708
SEED=163
EF=64
K=10

PASSED=0
FAILED=0

pass() { PASSED=$((PASSED + 1)); printf "${GREEN}  PASS${NC} | %s\n" "$1"; }
fail() { FAILED=$((FAILED + 1)); printf "${RED}  FAIL${NC} | %s\n" "$1"; }
info() { printf "${BLUE}  >>>>${NC}  %s\n" "$1"; }

cleanup() {
    if [ -n "${SERVER_PID:-}" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    [ -n "${MDB_TEST_KEEP:-}" ] || rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if [ ! -x "$MDB" ]; then
    echo "ERROR: mdb binary not found at $MDB"
    exit 1
fi
if ss -tlnp 2>/dev/null | grep -q ":$PORT "; then
    echo "ERROR: port $PORT already in use (set MDB_TEST_PORT)"
    exit 1
fi

query() {
    curl -s --fail-with-body --max-time 300 -H "Accept: text/csv" -X POST \
        "http://localhost:$PORT" --data-binary "$1"
}

# =============================================================================
# Setup: Cora with splits, embeddings written back, HNSW index over them
# =============================================================================
info "Setup: import, project, sample, train with writeProperty, index"

# The dataset is not versioned; a worktree can point at another checkout's copy.
CORA_DIR="${MDB_CORA_DIR:-$PROJECT_DIR/data/example/gql/cora}"
CORA_GQL="$CORA_DIR/cora.gql"
CORA_NPY="$CORA_DIR/cora_features.npy"
python3 "$PROJECT_DIR/tests/gnn_cora_splits.py" "$CORA_GQL" "$WORK_DIR/cora.gql"
"$MDB" import "$WORK_DIR/cora.gql" "$DB_DIR" --with-tensors "$CORA_NPY" > "$WORK_DIR/import.log" 2>&1

# The debug log carries each query's plan with its iterator statistics.
"$MDB" server "$DB_DIR" --port "$PORT" --browser false --log-debug true \
    --log-path "$SERVER_LOG" > /dev/null 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 60); do
    query "RETURN 1" > /dev/null 2>&1 && break
    sleep 0.5
done

query "CALL graph_project('cora', 'Paper', 'CITES', {
    orientation: 'UNDIRECTED', includeFeatures: 'node_features', labelProperty: 'label',
    splitProperty: 'split', nodeProperties: ['label'], indexSet: 'ALL'
}) YIELD nodeCount RETURN nodeCount" > "$WORK_DIR/project.csv"
query "CALL gnn_offline_sample('cora', 'cora_s', [5, 10], {
    batchSize: 64, randomSeed: 42, usePredefinedSplits: true, orientation: 'UNDIRECTED'
}) YIELD totalBatches RETURN totalBatches" > /dev/null
query "CALL gnn_build_feature_store('cora_s', 'node_features', {gpu_budget_mb: 0, cpu_budget_mb: 100})
    YIELD l1Nodes RETURN l1Nodes" > /dev/null
query "CALL gnn_train('cora_s', 'node_features', {
    epochs: 10, randomSeed: 42, writeProperty: 'embedding', saveOnBestVal: false, saveFinal: false
}) YIELD nodesWritten RETURN nodesWritten" > "$WORK_DIR/train.csv"
query "CALL gnn_hnsw_create_property('cora_idx', 'embedding', {projection: 'cora', metric: 'cosine', seed: 42})
    YIELD nodeCount RETURN nodeCount" > "$WORK_DIR/index.csv"

WRITTEN=$(tail -n 1 "$WORK_DIR/train.csv" | tr -d '[:space:]')
INDEXED=$(tail -n 1 "$WORK_DIR/index.csv" | tr -d '[:space:]')
if [ "$WRITTEN" = "$N" ] && [ "$INDEXED" = "$N" ]; then
    pass "Setup: $N embeddings written and indexed"
else
    fail "Setup: wrote '$WRITTEN' and indexed '$INDEXED' nodes (expected $N)"
    exit 1
fi

# =============================================================================
# 1. The stream: every node once, nearest first, top-k as gnn_hnsw_search
# =============================================================================
info "1. Full stream against gnn_hnsw_search and against brute force"

query "USE cora CALL gnn_hnsw_scan('cora_idx', $SEED, $EF) YIELD node, nodeId, distance, rank
    MATCH (node) RETURN nodeId, node.label, distance, rank" > "$WORK_DIR/stream.csv"
query "USE cora CALL gnn_hnsw_search('cora_idx', $SEED, $K, $EF) YIELD nodeId, distance
    RETURN nodeId, distance" > "$WORK_DIR/search.csv"
query "USE cora MATCH (a), (b) WHERE element_id(a) = '_n$SEED'
    RETURN element_id(b) AS b, b.label AS lbl, cosineDistance(a.embedding, b.embedding) AS d
    ORDER BY d" > "$WORK_DIR/brute.csv"

# Prints one PASS/FAIL line per check; the shell counts them.
CHECKS=$(python3 - "$WORK_DIR" "$N" "$K" "$SEED" <<'EOF'
import csv, sys
work, n, k, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = list(csv.DictReader(open(f"{work}/stream.csv")))
ids = [r["nodeId"] for r in rows]
dist = [float(r["distance"]) for r in rows]
ranks = [int(r["rank"]) for r in rows]
def check(ok, msg):
    print(("PASS" if ok else "FAIL") + "|" + msg)

# The search follows the index graph out from the seed, so a node that graph
# leaves unreachable never comes out; none may come out twice.
check(len(set(ids)) == len(ids) and len(ids) >= n - n // 100,
      f"stream yields distinct nodes and reaches at least 99% of the {n} ({len(ids)} rows, {len(set(ids))} distinct)")
check(ranks == list(range(1, len(ranks) + 1)), "rank counts the rows 1, 2, 3, ...")
check(ids[0] == seed and dist[0] == 0.0, f"first row is the seed at distance 0 (got {ids[0]}, {dist[0]})")
# Within a batch rows come by increasing distance; a later batch can reach a
# node slightly nearer than the end of an earlier one, so allow rare decreases.
inversions = [i + 2 for i, (a, b) in enumerate(zip(dist, dist[1:])) if b < a]
check(len(inversions) <= len(dist) // 100,
      f"distances decrease at most at 1% of the steps ({len(inversions)} decreases, at ranks {inversions[:8]})")
check(not inversions or inversions[0] > 10 * k,
      f"no decrease among the first {10 * k} rows (first at rank {inversions[0] if inversions else 'none'})")

search = [r["nodeId"] for r in csv.DictReader(open(f"{work}/search.csv"))]
check(ids[:k] == search, f"first {k} rows equal gnn_hnsw_search top-{k}")

brute_rows = list(csv.DictReader(open(f"{work}/brute.csv")))
brute = [r["b"].lstrip("_n") for r in brute_rows]
brute_d = [r["d"] for r in brute_rows]
# Equal distances may come in either order, so compare (distance, id) sorted.
stream_top = sorted(zip(dist[:50], ids[:50]))
brute_top = sorted((float(d), b) for b, d in zip(brute[:50], brute_d[:50]))
check(stream_top == brute_top and dist[:50] == sorted(dist[:50]),
      f"first 50 rows are the 50 nearest by brute force, in order up to ties ({len(set(ids[:50]) & set(brute[:50]))} of 50 shared)")
EOF
)
while IFS='|' read -r verdict msg; do
    if [ "$verdict" = "PASS" ]; then pass "$msg"; else fail "$msg"; fi
done <<< "$CHECKS"

# =============================================================================
# 2. Selective pattern with LIMIT k: the first k matches of the stream
# =============================================================================
info "2. Selective patterns with LIMIT $K against the filtered stream and brute force"

# Node pattern: the seed is class 1, so class 5 lies deep in the stream.
query "USE cora CALL gnn_hnsw_scan('cora_idx', $SEED, $EF) YIELD node, nodeId, distance, rank
    MATCH (node) WHERE node.label = 5 RETURN nodeId, distance, rank LIMIT $K" > "$WORK_DIR/sel_node.csv"
query "USE cora MATCH (a), (b) WHERE element_id(a) = '_n$SEED' AND b.label = 5
    RETURN element_id(b) AS b, cosineDistance(a.embedding, b.embedding) AS d
    ORDER BY d LIMIT $K" > "$WORK_DIR/sel_node_brute.csv"

# Edge pattern: nodes that cite or are cited by a class-5 paper.
query "USE cora CALL gnn_hnsw_scan('cora_idx', $SEED, $EF) YIELD node, nodeId, distance, rank
    MATCH (node)-[:CITES]-(m) WHERE m.label = 5
    RETURN DISTINCT nodeId, distance, rank LIMIT $K" > "$WORK_DIR/sel_edge.csv"
query "USE cora MATCH (b)-[:CITES]-(m) WHERE m.label = 5 RETURN DISTINCT element_id(b) AS b" \
    > "$WORK_DIR/sel_edge_set.csv"
query "USE cora MATCH (a), (b)-[:CITES]-(m) WHERE element_id(a) = '_n$SEED' AND m.label = 5
    RETURN DISTINCT element_id(b) AS b, cosineDistance(a.embedding, b.embedding) AS d
    ORDER BY d LIMIT $K" > "$WORK_DIR/sel_edge_brute.csv"

CHECKS=$(python3 - "$WORK_DIR" "$K" <<'EOF'
import csv, sys
work, k = sys.argv[1], int(sys.argv[2])
def check(ok, msg):
    print(("PASS" if ok else "FAIL") + "|" + msg)
stream = list(csv.DictReader(open(f"{work}/stream.csv")))

got = [r["nodeId"] for r in csv.DictReader(open(f"{work}/sel_node.csv"))]
want = [r["nodeId"] for r in stream if r["node.label"] == "5"][:k]
check(got == want, f"node pattern: the {len(got)} rows are the first {k} class-5 nodes of the stream")
brute = [r["b"].lstrip("_n") for r in csv.DictReader(open(f"{work}/sel_node_brute.csv"))]
check(got == brute, f"node pattern: same {k} nodes, same order, as brute force over all nodes")

got = [r["nodeId"] for r in csv.DictReader(open(f"{work}/sel_edge.csv"))]
match = {r["b"].lstrip("_n") for r in csv.DictReader(open(f"{work}/sel_edge_set.csv"))}
want = [r["nodeId"] for r in stream if r["nodeId"] in match][:k]
check(got == want, f"edge pattern: the {len(got)} rows are the first {k} stream nodes next to a class-5 paper")
brute = [r["b"].lstrip("_n") for r in csv.DictReader(open(f"{work}/sel_edge_brute.csv"))]
check(got == brute, f"edge pattern: same {k} nodes, same order, as brute force")
rank = [int(r["rank"]) for r in csv.DictReader(open(f"{work}/sel_edge.csv"))]
print(f"INFO|edge pattern reached its {k}th match at stream rank {rank[-1] if rank else 0}")
EOF
)
while IFS='|' read -r verdict msg; do
    case "$verdict" in
        PASS) pass "$msg" ;;
        FAIL) fail "$msg" ;;
        *) info "$msg" ;;
    esac
done <<< "$CHECKS"

# =============================================================================
# 3. Loose pattern with LIMIT k: the stream stops early
# =============================================================================
info "3. Loose pattern with LIMIT $K stops the stream"

LOG_START=$(wc -l < "$SERVER_LOG")
query "USE cora CALL gnn_hnsw_scan('cora_idx', $SEED, $EF) YIELD node, nodeId, distance, rank
    MATCH (node)-[:CITES]-(m) RETURN DISTINCT nodeId, rank LIMIT $K" > "$WORK_DIR/loose.csv"
sleep 0.5
LAST_RANK=$(tail -n 1 "$WORK_DIR/loose.csv" | cut -d',' -f2 | tr -d '[:space:]')
ROWS=$(($(wc -l < "$WORK_DIR/loose.csv") - 1))
# The statistics line printed just above the CallProcedure line of the plan
# that ran: "[begin: B next: X reset: R results: Y]".
PULLED=$(tail -n +"$((LOG_START + 1))" "$SERVER_LOG" \
    | grep -B1 "CallProcedure(gnn_hnsw_scan" | grep -oE "results: [0-9]+" | tail -n 1 | grep -oE "[0-9]+" || true)

if [ "$ROWS" = "$K" ] && [ -n "$LAST_RANK" ] && [ "$LAST_RANK" -lt "$N" ]; then
    pass "loose pattern: $K rows, the last at stream rank $LAST_RANK of $N"
else
    fail "loose pattern: $ROWS rows, last rank '$LAST_RANK' (expected $K rows and a rank below $N)"
fi
if [ -n "$PULLED" ] && [ "$PULLED" = "$LAST_RANK" ]; then
    pass "loose pattern: the procedure produced $PULLED rows, no more than the query used"
else
    fail "loose pattern: the procedure produced '$PULLED' rows (expected $LAST_RANK, from the debug plan)"
fi

# =============================================================================
# 4. Argument errors
# =============================================================================
info "4. Argument errors"

# The server answers a failed procedure with an error status, so curl fails
# while still printing the message; read the message, not the status.
ERR=$(query "CALL gnn_hnsw_scan('no_such_idx', $SEED, $EF) YIELD nodeId RETURN nodeId" 2>/dev/null || true)
if grep -q "no_such_idx" <<< "$ERR"; then
    pass "unknown index is reported by name"
else
    fail "unknown index was not reported: $ERR"
fi
ERR=$(query "CALL gnn_hnsw_scan('cora_idx', $SEED, 0) YIELD nodeId RETURN nodeId" 2>/dev/null || true)
if grep -q "Invalid ef" <<< "$ERR"; then
    pass "ef = 0 is rejected"
else
    fail "ef = 0 was not rejected: $ERR"
fi

echo ""
echo "Passed: $PASSED  Failed: $FAILED"
[ "$FAILED" -eq 0 ]
