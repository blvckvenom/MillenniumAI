"""Fuzzing campaigns over generated GQL queries, against a Debug build with sanitizers.

--mode crash: every query on one server; a crash, a closed connection, a timeout, a sanitizer or
trace line in the log, or a construct that must be refused and is not, is a finding.
--mode optimization: every query on two servers, folding on and off. --mode tlp: ternary logic
partitioning of generated WHERE predicates. Each worker owns its servers and a slice of the seeds.

Every finding is saved with its seed, its query and how it ended. It is then run again on
restarted servers and reduced only if it fails the same way again; a reduction keeps a candidate
only when it fails like the original. A reduction against a server the finding left dead, or of a
failure that does not repeat, would keep candidates that fail for another reason.

A query gets --timeout seconds of silence; an answer that keeps trickling in is cut a little after
that by killing its server, and a timed-out server is always killed, since it is still busy with
the query. Either way the query is a timeout and its server is restarted.

Exit status: 0 without findings, 1 with findings, 2 when the run is incomplete (a worker failed)
or the arguments are wrong. summary.json counts findings by kind, the reasons for 400 answers to
valid queries and for 500 answers (each with the first seed that gave it), comparisons skipped by
reason, and findings that did not repeat.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import oracles
import server as srv
from generator import GenQuery, Generator, TlpCase
from minimize import minimize

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(__file__).resolve().parent / "data/fuzz.gql"
ENV = srv.sanitizer_env()

# A reduction candidate can cost a server restart or a whole timeout: both are capped per finding.
REDUCE_BUDGET = 60
REDUCE_SECONDS = 300.0
# What a finding keeps of the server log.
TAIL_LINES = 60
REPORT_LINES = 120
LINE_CHARS = 2000
PROGRESS_EVERY = 500


@dataclass
class _Server(srv.MdbServer):
    """A server whose queries also have a wall-clock limit.

    The client's timeout bounds each socket operation, so an answer that sends a byte now and then
    never times out. After query_timeout plus slack seconds the server is killed, which ends the
    read, and the query is a timeout. The slack covers what send_query does once the connection
    ends: up to 10 s for a crashing server to exit and 3 s for the query log, so a crash with a
    slow sanitizer report is not taken for a timeout.
    """

    query_timeout: float = 60.0
    slack: float = 15.0

    def query(self, text: str, timeout: float | None = None) -> srv.Outcome:
        limit = self.query_timeout if timeout is None else timeout
        process = self.process
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            if process is not None and process.poll() is None:
                process.kill()

        timer = threading.Timer(limit + self.slack, expire)
        timer.daemon = True
        timer.start()
        try:
            outcome = super().query(text, timeout=limit)
        finally:
            timer.cancel()
        if expired.is_set():
            outcome = srv.Outcome("timeout", detail=f"answer not complete after {limit + self.slack:g} s, server killed")
        if outcome.kind == "timeout":
            self.kill()
        return outcome

    def kill(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()


class _LogWatch:
    """The lines a server log gained since the last look, and how many match each fatal pattern.

    server.scan_log reads the whole log. A Debug server prints every plan, so its log grows by a
    kilobyte or two per query, and reading all of it after every query would make a long campaign
    quadratic; this keeps an offset instead. A line still being written is left for the next look,
    except when the server is gone and nothing will finish it.
    """

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.skip()

    def skip(self) -> None:
        try:
            self.offset = self.path.stat().st_size
        except FileNotFoundError:
            self.offset = 0

    def read(self, final: bool = False) -> tuple[dict[str, int], list[str]]:
        try:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                data = f.read()
        except FileNotFoundError:
            return {}, []
        end = len(data) if final else data.rfind(b"\n") + 1
        if end == 0:
            return {}, []
        self.offset += end
        # Lines end at the byte the server ends them with; str.splitlines() would also break on
        # U+2028 and the like inside a printed value.
        lines = data[:end].decode("utf-8", errors="replace").split("\n")
        if lines[-1] == "":
            lines.pop()
        counts: dict[str, int] = {}
        for line in lines:
            for name, pattern in srv.FATAL_PATTERNS.items():
                if pattern in line:
                    counts[name] = counts.get(name, 0) + 1
        return counts, lines


def _report(lines: list[str]) -> str:
    """The log from its first fatal line on: the start of a sanitizer report, with the stack that
    says where it failed, which a tail of the log can lose behind the shadow byte map."""
    for i, line in enumerate(lines):
        if any(pattern in line for pattern in srv.FATAL_PATTERNS.values()):
            return "\n".join(x[:LINE_CHARS] for x in lines[i:i + REPORT_LINES])
    return ""


def _log_tail(s: srv.MdbServer, lines: int = TAIL_LINES) -> str:
    try:
        with s.log_path.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - 256 * 1024))
            text = f.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(x[:LINE_CHARS] for x in text.rstrip("\n").split("\n")[-lines:])


def _save(out: Path, name: str, record: dict) -> None:
    (out / "findings").mkdir(parents=True, exist_ok=True)
    (out / "findings" / f"{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def _now() -> str:
    # The same form as `date -Is`, so a finding can be matched against the pauses a supervisor logs.
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _first_line(body: str) -> str:
    return body.strip().splitlines()[0][:90] if body.strip() else ""


def _reduce(query: GenQuery, fails: Callable[[GenQuery], bool], record: dict,
            seconds: float = REDUCE_SECONDS) -> GenQuery | None:
    """Runs the query again and, if it fails the same way, reduces it. Returns None, and says so in
    the record, when the failure does not come back: a pause of the run, a race or a state the
    servers lost when they restarted."""
    started = time.monotonic()
    if not fails(query):
        record["reproduced"] = False
        record["note"] = "did not fail again on restarted servers, so it was not reduced"
        return None
    record["reproduced"] = True
    candidates = 0
    stopped = False

    def bounded(candidate: GenQuery) -> bool:
        nonlocal candidates, stopped
        if time.monotonic() - started > seconds:
            stopped = True
            return False
        candidates += 1
        return fails(candidate)

    reduced = minimize(query, bounded, budget=REDUCE_BUDGET) if query.exprs else query
    record["reduction"] = {"candidates": candidates, "seconds": round(time.monotonic() - started, 1),
                           "stopped_by_time": stopped}
    return reduced


def _recover(*servers: _Server) -> None:
    for s in servers:
        if not s.alive():
            s.restart()


def _crash_failure(q: GenQuery, o: srv.Outcome, log: dict[str, int]) -> tuple[str, frozenset[str]] | None:
    """What makes a query a finding in crash mode, or None: the transport failure, fatal lines in
    the log, or a construct that must be refused and was not; with the log patterns it printed."""
    if o.kind in oracles.TRANSPORT:
        what = o.kind
    elif log:
        what = "log"
    elif q.expect == "400" and o.http_status != 400:
        what = "not_refused"
    else:
        return None
    return what, frozenset(log)


def _same_failure(first: tuple[str, frozenset[str]], again: tuple[str, frozenset[str]] | None) -> bool:
    """The same transport failure and, when the log said why, one of the same patterns: a candidate
    that fails another way shows another defect, and keeping it would reduce to that one."""
    return again is not None and again[0] == first[0] and (not first[1] or bool(first[1] & again[1]))


def _label(failure: tuple[str, frozenset[str]]) -> str:
    what, patterns = failure
    return "+".join([what, *sorted(patterns)]) if patterns else what


_terminating = False
_stopping = False


def _terminate(signum, frame) -> None:
    """SIGTERM ends a worker through its finally, which stops its servers. A signal that comes
    while they are being stopped, or a second one, is only remembered: raising there would leave
    the rest of them running."""
    global _terminating
    first = not _terminating
    _terminating = True
    if first and not _stopping:
        raise SystemExit(128 + signum)


def _watch_parent(parent: int) -> None:
    """Ends this worker when the driver is gone, so that its servers are stopped, not left running."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGTERM)


class _Worker:
    def __init__(self, mode: str, exe: Path, out: Path, timeout: float, work: Path):
        self.mode, self.exe, self.out, self.timeout, self.work = mode, exe, out, timeout, work
        self.servers: list[_Server] = []
        self.stats = {"queries": 0, "findings": 0, "findings_by_kind": Counter(), "outcomes": Counter(),
                      "invalid_400": 0, "valid_total": 0, "invalid_400_reasons": Counter(), "invalid_400_examples": {},
                      "internal_500_reasons": Counter(), "internal_500_examples": {}, "skipped_by_reason": Counter(),
                      "not_reproduced": 0, "seconds": 0.0, "last_seed": None, "error": None}

    def server(self, name: str, env: dict[str, str]) -> _Server:
        work = self.work / name
        db = work / "db"
        if not db.exists():
            srv.import_db(self.exe, DATA, db)
        s = _Server(self.exe, db, work, threads=2, timeout_s=30, env={**ENV, **env}, query_timeout=self.timeout)
        self.servers.append(s)  # before start, so that a stop reaches it whatever happens there
        s.start()
        return s

    def found(self, name: str, kind: str, record: dict) -> None:
        """Counts and saves a finding before any server restarts, so that a server that cannot
        restart does not take the finding with it; done() saves it again once reduced."""
        self.stats["findings"] += 1
        self.stats["findings_by_kind"][kind] += 1
        _save(self.out, name, record)

    def done(self, name: str, record: dict, reduced: GenQuery | None, minimized: Callable[[GenQuery], dict]) -> None:
        if not record["reproduced"]:
            self.stats["not_reproduced"] += 1
        if reduced is not None:
            record.update(minimized(reduced))
        _save(self.out, name, record)

    def count(self, what: str, reason: str, seed: int) -> None:
        self.stats[f"{what}_reasons"][reason] += 1
        self.stats[f"{what}_examples"].setdefault(reason, seed)

    def crash(self, seed: int, q: GenQuery, main: _Server, watch: _LogWatch) -> None:
        o = main.query(q.text, timeout=self.timeout)
        log, lines = watch.read(final=not main.alive())
        self.stats["outcomes"][f"{q.expect}:{o.kind}:{o.http_status}"] += 1
        if q.expect == "any":
            self.stats["valid_total"] += 1
            if o.http_status == 400:
                self.stats["invalid_400"] += 1
                self.count("invalid_400", f"{q.kind}: {_first_line(o.body)}", seed)
        if o.http_status == 500:
            self.count("internal_500", f"{q.kind}: {_first_line(o.body)}", seed)
        first = _crash_failure(q, o, log)
        if first is None:
            return
        record = {"seed": seed, "found_at": _now(), "kind": "crash", "failure": _label(first), "query": q.text,
                  "outcome": oracles._describe(o), "log": log, "log_report": _report(lines), "log_tail": _log_tail(main)}

        def attempt(candidate: GenQuery) -> tuple[str, frozenset[str]] | None:
            watch.skip()
            r = main.query(candidate.text, timeout=self.timeout)
            again, _ = watch.read(final=not main.alive())
            if r.kind in oracles.TRANSPORT or not main.alive():
                main.restart()
            return _crash_failure(candidate, r, again)

        name = f"crash-{seed}"
        self.found(name, "crash", record)
        main.restart()
        reduced = _reduce(q, lambda c: _same_failure(first, attempt(c)), record)
        self.done(name, record, reduced, lambda r: {"minimized": r.text})
        _recover(main)
        watch.skip()

    def optimization(self, seed: int, q: GenQuery, main: _Server, off: _Server) -> None:
        if q.expect == "400":
            self.stats["skipped_by_reason"]["expect_400"] += 1
            return
        f = oracles.compare_optimization(main, off, q, skipped=self.stats["skipped_by_reason"])
        if f is None:
            return
        record = {"seed": seed, "found_at": _now(), **f}
        name = f"optimization-{seed}"
        self.found(name, f["kind"], record)
        if f["kind"] == "transport":
            main.restart()
            off.restart()

        def fails(candidate: GenQuery) -> bool:
            again = oracles.compare_optimization(main, off, candidate)
            _recover(main, off)
            return again is not None and again["kind"] == f["kind"]

        reduced = _reduce(q, fails, record)
        self.done(name, record, reduced, lambda r: {"minimized": r.text})
        _recover(main, off)

    def tlp(self, seed: int, case: TlpCase, main: _Server) -> None:
        f = oracles.check_tlp(main, case, skipped=self.stats["skipped_by_reason"])
        if f is None:
            return
        record = {"seed": seed, "found_at": _now(), "predicate": case.predicate.to_gql(), **f}
        name = f"tlp-{seed}"
        self.found(name, f["kind"], record)
        if f["kind"] == "transport":
            main.restart()

        def fails(candidate: GenQuery) -> bool:
            again = oracles.check_tlp(main, TlpCase(case.pattern, case.items, candidate.exprs[0]))
            _recover(main)
            return again is not None and again["kind"] == f["kind"]

        def minimized(r: GenQuery) -> dict:
            small = TlpCase(case.pattern, case.items, r.exprs[0])
            return {"minimized": small.queries()[1], "minimized_predicate": small.predicate.to_gql()}

        # Only the predicate is reduced; the pattern and the returned items stay.
        reduced = _reduce(GenQuery("{0}", [case.predicate], "tlp"), fails, record)
        self.done(name, record, reduced, minimized)
        _recover(main)

    def run(self, seeds: list[int]) -> None:
        started = time.monotonic()
        main = self.server("main", {})
        off = self.server("off", {"MDB_GQL_LITERAL_SIMPLIFICATION": "0"}) if self.mode == "optimization" else None
        watch = _LogWatch(main.log_path)
        for done, seed in enumerate(seeds, 1):
            self.stats["last_seed"] = seed
            g = Generator(seed)
            self.stats["queries"] += 1
            if self.mode == "crash":
                self.crash(seed, g.query(), main, watch)
            elif self.mode == "optimization":
                self.optimization(seed, g.query(), main, off)
            else:
                self.tlp(seed, g.tlp_case(), main)
            if done % PROGRESS_EVERY == 0:
                elapsed = time.monotonic() - started
                print(f"[fuzz {self.mode}] worker {seeds[0]}: {done}/{len(seeds)} seeds, {self.stats['findings']} "
                      f"findings, {done / elapsed:.1f} seeds/s", file=sys.stderr, flush=True)
        self.stats["seconds"] = round(time.monotonic() - started, 1)


def _worker(args: tuple) -> dict:
    global _stopping
    mode, exe, seeds, out, timeout = args
    signal.signal(signal.SIGTERM, _terminate)
    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True).start()
    w = _Worker(mode, exe, out, timeout, out / f"worker-{seeds[0]}")
    try:
        w.run(seeds)
    except Exception:
        # A server that cannot be started or restarted ends this worker; the others go on, and
        # the run is reported as incomplete instead of losing every worker's results.
        w.stats["error"] = f"worker from seed {seeds[0]}, at seed {w.stats['last_seed']}: {traceback.format_exc(limit=6)}"
    finally:
        _stopping = True
        for s in w.servers:
            s.stop()
        _stopping = False
        if _terminating:
            os._exit(143)  # a pool worker would otherwise wait for the next job of a driver that is gone
    return w.stats


def _merge(results: list[dict], key: str) -> dict[str, int]:
    merged: Counter = Counter()
    for r in results:
        merged.update(r[key])
    return dict(sorted(merged.items(), key=lambda kv: (-kv[1], kv[0])))


def _merge_examples(results: list[dict], key: str) -> dict[str, int]:
    merged: dict[str, int] = {}
    for r in results:
        for reason, seed in r[key].items():
            merged[reason] = min(seed, merged.get(reason, seed))
    return dict(sorted(merged.items()))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["crash", "optimization", "tlp"], required=True)
    p.add_argument("--executable", type=Path, required=True)
    p.add_argument("--seeds", required=True, help="START:END, END excluded")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--out", type=Path, default=ROOT / f"tests/gql/tmp/robustness/fuzz-{int(time.time())}")
    a = p.parse_args(argv)
    try:
        start, end = (int(x) for x in a.seeds.split(":"))
    except ValueError:
        p.error("--seeds takes START:END")
    if start >= end:
        p.error("--seeds takes START:END with START below END")
    if a.workers < 1 or a.timeout <= 0:
        p.error("--workers must be at least 1 and --timeout above 0")
    if not a.executable.is_file():
        p.error(f"--executable {a.executable} is not a file")
    findings_dir = a.out / "findings"
    if (a.out / "summary.json").exists() or (findings_dir.is_dir() and any(findings_dir.iterdir())):
        print(f"{a.out} already holds the results of a run; give a new --out", file=sys.stderr)
        return 2
    seeds = list(range(start, end))
    workers = min(a.workers, len(seeds))
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.mode, a.executable.resolve(), seeds[i::workers], a.out, a.timeout) for i in range(workers)]
    started = time.monotonic()
    results: list[dict] = []
    errors: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for job, future in zip(jobs, futures):
            try:
                r = future.result()
            except Exception as exc:  # the worker process itself died
                errors.append(f"worker from seed {job[2][0]}: {type(exc).__name__}: {exc}")
                continue
            results.append(r)
            if r["error"]:
                errors.append(r["error"])
    total = {"mode": a.mode, "seeds": a.seeds, "workers": a.workers, "per_worker": results,
             "queries": sum(r["queries"] for r in results), "findings": sum(r["findings"] for r in results),
             "not_reproduced": sum(r["not_reproduced"] for r in results), "errors": errors,
             "seconds": round(time.monotonic() - started, 1)}
    for key in ("findings_by_kind", "invalid_400_reasons", "internal_500_reasons", "skipped_by_reason"):
        total[key] = _merge(results, key)
    for key in ("invalid_400_examples", "internal_500_examples"):
        total[key] = _merge_examples(results, key)
    valid = sum(r["valid_total"] for r in results)
    total["invalid_400_rate"] = (sum(r["invalid_400"] for r in results) / valid) if valid else 0.0
    (a.out / "summary.json").write_text(json.dumps(total, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in total.items() if k != "per_worker"}, indent=2, ensure_ascii=False))
    return 2 if errors else 1 if total["findings"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
