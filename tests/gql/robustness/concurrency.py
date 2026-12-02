"""Rounds of simultaneous read queries against one server: the server must survive every round.

Each round starts --threads queries at the same instant (a barrier) and then checks that the
process is alive and still answers RETURN 1. At the end the server stops with SIGTERM and its log
must hold none of server.FATAL_PATTERNS, ThreadSanitizer reports included. Every tenth round one
thread sends a CALL, which takes the server-wide lock of editable queries.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import threading
import time
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "tests/gql/test_suites/crash_regressions/crash_regressions.gql"

# Analysis-heavy read queries over crash_regressions.gql. None may contain call or project in
# any letter case except EDITABLE_TEMPLATE: the server serializes those.
TEMPLATES = [
    "MATCH (a:R)-[e1:E]->(b:R)-[e2:E]->(c:R)-[e3:E]->(d:R) RETURN a.k, b.k, c.k, d.k",
    "MATCH (a:R) RETURN a.k, ABS(a.k - 3) AS x, a.k * 2 + 1 AS y, "
    "CASE WHEN a.k > 1 THEN 'big' ELSE 'small' END AS z, UPPER(a.c) AS u, LEFT('abcdef', 3) AS l, "
    "COALESCE(a.missing, 0) AS m",
    "MATCH (s:S) WHERE CHAR_LENGTH(s.w) > 0 AND (s.w = 'hi' OR s.w <> 'x') "
    "RETURN s.w, TRIM(s.w) AS t, BTRIM(s.w, 'x') AS b",
    "MATCH (a:R) RETURN a.k, CASE WHEN a.k = 0 THEN CASE WHEN a.c = 'x' THEN 1 ELSE 2 END "
    "WHEN a.k = 1 THEN CASE a.c WHEN 'x' THEN 3 ELSE 4 END ELSE 5 END AS n",
    "MATCH (a:R), (s:S) RETURN count(*) AS c",
    "LET x = 1 LET y = x + 1 RETURN x, y, x * y AS z",
    "MATCH (a:R) WHERE a.k IN [0, 1, 2] RETURN a.k ORDER BY a.k",
    "RETURN " + " + ".join(str(i) for i in range(60)) + " AS total",
]
EDITABLE_TEMPLATE = "CALL graph_exists('none') YIELD exists RETURN exists"


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", required=True, type=Path)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--prefix", default="", help='command prefix, e.g. "setarch x86_64 -R"')
    p.add_argument("--env", action="append", default=[], help="K=V for the server environment")
    p.add_argument("--out", type=Path, default=ROOT / f"tests/gql/tmp/robustness/concurrency-{int(time.time())}")
    p.add_argument("--check-templates", action="store_true", help="run each template once and stop")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    prefix = shlex.split(args.prefix)
    env = dict(item.split("=", 1) for item in args.env)
    args.out.mkdir(parents=True, exist_ok=True)
    db = args.out / "db"
    if not db.exists():
        srv.import_db(args.executable, args.data, db, prefix)
    server = srv.MdbServer(args.executable, db, args.out, threads=args.threads, timeout_s=600,
                           env=env, prefix=prefix, query_log=False)
    server.start()
    failures: list[str] = []
    rounds_done = 0
    try:
        if args.check_templates:
            for t in [*TEMPLATES, EDITABLE_TEMPLATE]:
                o = server.query(t, timeout=600)
                if o.kind != "result":
                    failures.append(f"template gave {o.kind} {o.http_status}: {t[:80]} :: {o.body[:200]}")
        else:
            for r in range(args.rounds):
                barrier = threading.Barrier(args.threads)
                kinds: list[str] = [""] * args.threads

                def run(i: int, r: int = r, barrier: threading.Barrier = barrier) -> None:
                    text = TEMPLATES[(r + i) % len(TEMPLATES)]
                    if i == 0 and r % 10 == 9:
                        text = EDITABLE_TEMPLATE
                    barrier.wait()
                    kinds[i] = server.query(text, timeout=600).kind

                threads = [threading.Thread(target=run, args=(i,)) for i in range(args.threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                # Every template, the CALL one included, answers a result when it runs alone
                # (--check-templates), so any other kind, or the "" of a worker that raised, is a
                # failure of running them together.
                bad = [k for k in kinds if k != "result"]
                if bad or not server.alive() or server.query("RETURN 1").kind != "result":
                    failures.append(f"round {r}: {kinds}, alive={server.alive()}")
                    break
                rounds_done = r + 1
    finally:
        exit_code = server.stop()
    patterns = srv.scan_log(server.log_path)
    tsan_files = sorted(str(p) for p in args.out.glob("tsan*"))
    tsan_reports = sum(Path(f).read_text(errors="replace").count("WARNING: ThreadSanitizer") for f in tsan_files)
    summary = {
        "rounds_requested": 0 if args.check_templates else args.rounds,
        "rounds_completed": rounds_done,
        "threads": args.threads,
        "exit_code": exit_code,
        "failures": failures,
        "log_patterns": patterns,
        "tsan_files": tsan_files,
        "tsan_reports": tsan_reports,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    clean = not failures and tsan_reports == 0 and all(v == 0 for v in patterns.values())
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
