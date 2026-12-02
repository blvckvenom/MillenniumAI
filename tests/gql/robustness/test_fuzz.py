"""Tests for the fuzzing driver, against a stand-in for mdb that crashes, hangs, trickles an
answer, refuses or answers on cue."""
from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path

import fuzz
from catalog import NOT_SUPPORTED_QUERIES
from generator import GenQuery, Generator, Node
from minimize import minimize

FUZZ = Path(__file__).resolve().parent / "fuzz.py"

# A stand-in for `mdb import` and `mdb server`. The environment says what it does with a query
# that contains a given text: FAKE_CRASH_ON prints an AddressSanitizer line and exits without
# answering, FAKE_UBSAN_ON does the same with an UndefinedBehaviorSanitizer line when no
# AddressSanitizer cue acted, FAKE_HANG_ON never answers, FAKE_DRIBBLE_ON sends one byte every
# 0.1 s for FAKE_DRIBBLE_SECONDS, FAKE_TRACE_ON prints a parser trace line and answers,
# FAKE_500_ON answers 500; the FAKE_OFF_* variants act only on a server with folding off, and
# FAKE_DIFF_ON makes that server answer another row. After a crash with FAKE_NO_RESTART set, no
# server starts again. With FAKE_ONCE set, a cue acts once in the whole test. With FAKE_TLP set, a
# query with a WHERE answers by its place after the last query without one, the order in which the
# partitioning oracle sends them: WHERE p keeps the row (FAKE_TLP_DROP_ON drops it), NOT and IS
# NULL return nothing, and the unpushed form keeps it. Constructs the generator marks as refused
# answer 400, except one that contains FAKE_ACCEPT_ON, which is answered as a valid query. Every
# server writes its pid to FAKE_PIDS, and its q_start and q_end records to its --query-log
# directory before it answers, as mdb does. FAKE_REFUSED names a JSON file with more texts that
# answer 400: run_fuzz writes there the queries the generator expects refused in its seeds.
FAKE_MDB = r'''#!{python}
import http.server, json, os, sys, time

env = os.environ
REFUSED = set(json.loads({refused}))
if env.get("FAKE_REFUSED"):
    with open(env["FAKE_REFUSED"], encoding="utf-8") as f:
        REFUSED.update(json.load(f))
args = sys.argv[1:]
if args[0] == "import":
    os.makedirs(args[2])
    sys.exit(0)
folding_off = env.get("MDB_GQL_LITERAL_SIMPLIFICATION") == "0"
if (folding_off and env.get("FAKE_OFF_FAILS_TO_START")) or os.path.exists(env.get("FAKE_NO_RESTART", "\0")):
    print("fake: refusing to start", flush=True)
    sys.exit(1)
open(os.path.join(env["FAKE_PIDS"], str(os.getpid())), "w").close()
port = int(args[args.index("-p") + 1])
segment = os.path.join(args[args.index("--query-log") + 1], f"fake-{os.getpid()}.0001.jsonl")
state = {"id": 0, "where": 0}


def fires(name, text, off_only=False):
    cue = env.get(name)
    if not cue or cue not in text or (off_only and not folding_off):
        return False
    once = env.get("FAKE_ONCE")
    if once:
        if os.path.exists(once):
            return False
        open(once, "w").close()
    return True


def log(record):
    with open(segment, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def rows(text):
    if not env.get("FAKE_TLP"):
        return "v\n2\n" if fires("FAKE_DIFF_ON", text, off_only=True) else "v\n1\n"
    if " WHERE " not in text:
        state["where"] = 0
        return "v\n1\n"
    state["where"] += 1
    if state["where"] == 1:
        return "v\n" if fires("FAKE_TLP_DROP_ON", text) else "v\n1\n"
    return "v\n1\n" if state["where"] == 4 else "v\n"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        text = self.rfile.read(int(self.headers["Content-Length"])).decode()
        state["id"] += 1
        rid = state["id"]
        log({"v": 1, "ev": "q_start", "id": rid, "text": text})
        time.sleep(float(env.get("FAKE_DELAY", "0")))
        if fires("FAKE_CRASH_ON", text) or fires("FAKE_OFF_CRASH_ON", text, off_only=True):
            print("==1==ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000", flush=True)
            if env.get("FAKE_NO_RESTART"):
                open(env["FAKE_NO_RESTART"], "w").close()
            os._exit(1)
        if fires("FAKE_UBSAN_ON", text):
            print("fake.cc:1:1: runtime error: signed integer overflow", flush=True)
            os._exit(1)
        if fires("FAKE_HANG_ON", text) or fires("FAKE_OFF_HANG_ON", text, off_only=True):
            time.sleep(60)
        if fires("FAKE_DRIBBLE_ON", text):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"v\n")
            for _ in range(int(10 * float(env.get("FAKE_DRIBBLE_SECONDS", "60")))):
                self.wfile.write(b"1")
                self.wfile.flush()
                time.sleep(0.1)
            return
        if fires("FAKE_TRACE_ON", text):
            print("> visitFakeRule", flush=True)
        if (text in REFUSED or "PROPERTY_EXISTS(" in text) and not fires("FAKE_ACCEPT_ON", text):
            status, body = 400, "Query Exception: not supported"
        elif fires("FAKE_500_ON", text):
            status, body = 500, "Logic Error: fake internal error\nsecond line"
        else:
            status, body = 200, rows(text)
        log({"v": 1, "ev": "q_end", "id": rid, "status": "ok"})
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def seeds_with(text: str, stop: int, *, tlp: bool = False, valid_only: bool = False) -> list[int]:
    out = []
    for seed in range(1, stop):
        g = Generator(seed)
        if tlp:
            if text in g.tlp_case().predicate.to_gql():
                out.append(seed)
            continue
        q = g.query()
        if text in q.text and (not valid_only or q.expect == "any"):
            out.append(seed)
    return out


def first_seed(text: str, *, valid_only: bool = False) -> int:
    """The first seed whose query contains text. The shapes changed the query of seed 1, so the
    tests that need a query with some text run on the first seed whose query has it."""
    for seed in itertools.count(1):
        q = Generator(seed).query()
        if text in q.text and (not valid_only or q.expect == "any"):
            return seed


def refused_queries(mode: str, seeds: str) -> list[str]:
    """The queries the generator expects refused in the seeds of a run, which the stand-in refuses."""
    if mode == "tlp":
        return []
    start, end = (int(x) for x in seeds.split(":"))
    return [q.text for q in (Generator(s).query() for s in range(start, end)) if q.expect == "400"]


# The seed whose query holds TRIM((UPPER(...)) and is valid: the pinned tests below run on it.
SEED = first_seed("TRIM((UPPER(", valid_only=True)


class FakeCase(unittest.TestCase):
    """A temporary directory with the stand-in mdb; every server it started is gone at the end."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fuzz-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pids = self.tmp / "pids"
        self.pids.mkdir()
        self.addCleanup(self._kill_leftovers)
        self.fake = self.tmp / "fake-mdb"
        self.fake.write_text(FAKE_MDB.replace("{python}", sys.executable)
                             .replace("{refused}", repr(json.dumps(NOT_SUPPORTED_QUERIES))), encoding="utf-8")
        self.fake.chmod(0o755)

    def _server_pids(self) -> list[int]:
        return [int(p.name) for p in self.pids.iterdir()]

    def _kill_leftovers(self):
        for pid in self._server_pids():
            if _alive(pid):
                os.kill(pid, 9)

    def assert_no_server_left(self, wait: float = 10.0):
        deadline = time.monotonic() + wait
        while any(_alive(p) for p in self._server_pids()) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual([p for p in self._server_pids() if _alive(p)], [])

    def env(self, **fake) -> dict[str, str]:
        return {**os.environ, "FAKE_PIDS": str(self.pids), **fake}


class FuzzRunTest(FakeCase):
    def run_fuzz(self, mode: str, seeds: str, *, workers: int = 1, timeout: float = 5.0, out: Path | None = None,
                 wait: float = 120.0, **fake):
        out = out or self.tmp / f"out-{mode}"
        refused = self.tmp / f"refused-{mode}-{seeds.replace(':', '-')}.json"
        refused.write_text(json.dumps(refused_queries(mode, seeds)), encoding="utf-8")
        p = subprocess.run([sys.executable, str(FUZZ), "--mode", mode, "--executable", str(self.fake),
                            "--seeds", seeds, "--workers", str(workers), "--out", str(out), "--timeout", str(timeout)],
                           env=self.env(**fake, FAKE_REFUSED=str(refused)), capture_output=True, text=True, timeout=wait)
        summary_path = out / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        findings = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "findings").glob("*.json"))}
        self.assert_no_server_left()
        return p, summary, findings

    def test_a_crash_is_reduced_on_a_restarted_server(self):
        expected = seeds_with("UPPER(", 41)
        self.assertTrue(expected)
        p, summary, findings = self.run_fuzz("crash", "1:41", workers=2, FAKE_CRASH_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual((summary["queries"], summary["findings"], summary["findings_by_kind"]),
                         (40, len(expected), {"crash": len(expected)}))
        self.assertEqual(sorted(findings), sorted(f"crash-{s}" for s in expected))
        for record in findings.values():
            self.assertEqual((record["outcome"]["kind"], record["failure"], record["reproduced"]),
                             ("crash", "crash+asan", True))
            self.assertIn("AddressSanitizer", record["log_report"])
            self.assertIn("UPPER(", record["minimized"])
            self.assertLessEqual(len(record["minimized"]), len(record["query"]))
        self.assertLess(sum(len(r["minimized"]) for r in findings.values()), sum(len(r["query"]) for r in findings.values()))

    def test_a_crash_that_does_not_come_back_is_not_reduced(self):
        self.assertIn("UPPER(", Generator(SEED).query().text)
        p, summary, findings = self.run_fuzz("crash", f"{SEED}:{SEED + 1}", FAKE_CRASH_ON="UPPER(",
                                             FAKE_ONCE=str(self.tmp / "once"))
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual((summary["findings"], summary["not_reproduced"]), (1, 1))
        record = findings[f"crash-{SEED}"]
        self.assertFalse(record["reproduced"])
        self.assertNotIn("minimized", record)
        self.assertIn("did not", record["note"])

    def test_a_log_finding_reduces_to_what_prints_the_line(self):
        # The fake answers 200 to everything: a reduction that took "not refused" or any answer
        # for the failure would throw UPPER away.
        p, summary, findings = self.run_fuzz("crash", f"{SEED}:{SEED + 1}", FAKE_TRACE_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"crash-{SEED}"]
        self.assertEqual((record["failure"], record["log"]), ("log+trace", {"trace": 1}))
        self.assertIn("UPPER(", record["minimized"])
        self.assertLess(len(record["minimized"]), len(record["query"]))

    def test_a_reduction_does_not_drift_into_another_failure(self):
        # The seed returns TRIM((UPPER('xxaxx'))): with TRIM it crashes, without it only the trace
        # line of UPPER is left, which is another failure.
        self.assertIn("TRIM((UPPER(", Generator(SEED).query().text)
        p, summary, findings = self.run_fuzz("crash", f"{SEED}:{SEED + 1}", FAKE_CRASH_ON="TRIM(",
                                             FAKE_TRACE_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"crash-{SEED}"]
        self.assertEqual(record["failure"], "crash+asan")
        self.assertIn("TRIM(", record["minimized"])

    def test_a_crash_reduction_keeps_the_sanitizer_that_reported_it(self):
        # Without TRIM, UPPER still takes the server down, but UndefinedBehaviorSanitizer reports
        # it: the same transport failure from another defect.
        self.assertIn("TRIM((UPPER(", Generator(SEED).query().text)
        p, summary, findings = self.run_fuzz("crash", f"{SEED}:{SEED + 1}", FAKE_CRASH_ON="TRIM(",
                                             FAKE_UBSAN_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"crash-{SEED}"]
        self.assertEqual((record["failure"], record["reproduced"]), ("crash+asan", True))
        self.assertIn("TRIM(", record["minimized"])

    def test_a_construct_that_is_not_refused_is_a_finding(self):
        expected = [s for s in seeds_with("PROPERTY_EXISTS(", 41) if Generator(s).query().expect == "400"]
        self.assertTrue(expected)
        p, summary, findings = self.run_fuzz("crash", "1:41", workers=2, FAKE_ACCEPT_ON="PROPERTY_EXISTS(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(sorted(findings), sorted(f"crash-{s}" for s in expected))
        for record in findings.values():
            self.assertEqual((record["failure"], record["outcome"]["http_status"], record["reproduced"]),
                             ("not_refused", 200, True))
            self.assertIn("PROPERTY_EXISTS(", record["minimized"])

    def test_internal_errors_are_counted_with_an_example(self):
        # Most queries name a column and answer 500 (the readiness probe RETURN 1 does not), so
        # most reasons come from both workers: the example of a reason is the first seed that gave
        # it in the run, not in one worker.
        expected = seeds_with(" AS ", 41, valid_only=True)
        p, summary, findings = self.run_fuzz("crash", "1:41", workers=2, FAKE_500_ON=" AS ")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(sum(summary["internal_500_reasons"].values()), len(expected))
        first: dict[str, int] = {}
        for seed in expected:
            first.setdefault(f"{Generator(seed).query().kind}: Logic Error: fake internal error", seed)
        self.assertEqual(summary["internal_500_examples"], first)
        self.assertEqual(summary["invalid_400_rate"], 0.0)

    def test_a_transport_finding_of_the_optimization_oracle_is_reduced_on_restarted_servers(self):
        expected = seeds_with("UPPER(", 41, valid_only=True)
        self.assertTrue(expected)
        p, summary, findings = self.run_fuzz("optimization", "1:41", workers=2, FAKE_OFF_CRASH_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(summary["findings_by_kind"], {"transport": len(expected)})
        for record in findings.values():
            self.assertEqual((record["kind"], record["off"]["kind"], record["reproduced"]), ("transport", "crash", True))
            # Against the server the crash left dead, every candidate is a transport failure too
            # and the reduction would throw away the construct that crashes it.
            self.assertIn("UPPER(", record["minimized"])

    def test_a_result_difference_is_reduced(self):
        expected = seeds_with("UPPER(", 41, valid_only=True)
        p, summary, findings = self.run_fuzz("optimization", "1:41", workers=2, FAKE_DIFF_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(summary["findings_by_kind"], {"result_difference": len(expected)})
        for record in findings.values():
            self.assertTrue(record["reproduced"])
            self.assertIn("UPPER(", record["minimized"])

    def test_an_optimization_reduction_keeps_the_kind_of_its_finding(self):
        # Seed 1 returns TRIM((UPPER('xxaxx'))): with TRIM the server without folding crashes;
        # without it that server answers another row, which is another finding.
        self.assertIn("TRIM((UPPER(", Generator(SEED).query().text)
        p, summary, findings = self.run_fuzz("optimization", f"{SEED}:{SEED + 1}", FAKE_OFF_CRASH_ON="TRIM(",
                                             FAKE_DIFF_ON="UPPER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"optimization-{SEED}"]
        self.assertEqual((record["kind"], record["off"]["kind"], record["reproduced"]), ("transport", "crash", True))
        self.assertIn("TRIM(", record["minimized"])

    def test_a_folding_server_crash_that_does_not_come_back_is_not_reduced(self):
        # The cue crashes whichever server gets the query first, the one that folds.
        self.assertIn("UPPER(", Generator(SEED).query().text)
        p, summary, findings = self.run_fuzz("optimization", f"{SEED}:{SEED + 1}", FAKE_CRASH_ON="UPPER(",
                                             FAKE_ONCE=str(self.tmp / "once"))
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"optimization-{SEED}"]
        self.assertEqual((record["kind"], record["on"]["kind"], record["reproduced"]), ("transport", "crash", False))
        self.assertNotIn("minimized", record)

    def test_skipped_comparisons_are_counted(self):
        refused = sum(Generator(s).query().expect == "400" for s in range(1, 41))
        p, summary, findings = self.run_fuzz("optimization", "1:41", workers=2)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((summary["findings"], findings), (0, {}))
        self.assertEqual(summary["skipped_by_reason"], {"expect_400": refused})

    def test_the_timeout_applies_to_the_oracles(self):
        self.assertIn("UPPER(", Generator(SEED).query().text)
        started = time.monotonic()
        p, summary, findings = self.run_fuzz("optimization", f"{SEED}:{SEED + 1}", timeout=1.0, wait=45.0,
                                             FAKE_OFF_HANG_ON="UPPER(", FAKE_ONCE=str(self.tmp / "once"))
        self.assertLess(time.monotonic() - started, 30.0)
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings[f"optimization-{SEED}"]
        self.assertEqual((record["kind"], record["off"]["kind"], record["reproduced"]), ("transport", "timeout", False))

    def test_a_tlp_finding_is_reduced(self):
        expected = seeds_with("POWER(", 41, tlp=True)
        self.assertTrue(expected)
        p, summary, findings = self.run_fuzz("tlp", "1:41", workers=2, FAKE_TLP="1", FAKE_TLP_DROP_ON="POWER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(sorted(findings), sorted(f"tlp-{s}" for s in expected))
        for seed in expected:
            record = findings[f"tlp-{seed}"]
            case = Generator(seed).tlp_case()
            self.assertEqual((record["kind"], record["reproduced"]), ("tlp_push_difference", True))
            self.assertEqual(record["predicate"], case.predicate.to_gql())
            self.assertIn("POWER(", record["minimized_predicate"])
            self.assertLessEqual(len(record["minimized_predicate"]), len(record["predicate"]))
            self.assertEqual(record["minimized"],
                             f"MATCH {case.pattern} WHERE {record['minimized_predicate']} RETURN {case.items}")

    def test_a_tlp_transport_finding_is_reduced_on_a_restarted_server(self):
        expected = seeds_with("POWER(", 21, tlp=True)
        self.assertTrue(expected)
        p, summary, findings = self.run_fuzz("tlp", "1:21", workers=2, FAKE_TLP="1", FAKE_CRASH_ON="POWER(")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(summary["findings_by_kind"], {"transport": len(expected)})
        self.assertEqual(sorted(findings), sorted(f"tlp-{s}" for s in expected))
        for record in findings.values():
            self.assertEqual((record["kind"], record["reproduced"]), ("transport", True))
            # Against the server the crash left dead, every candidate is a transport failure too
            # and the reduction would end in a bare literal.
            self.assertIn("POWER(", record["minimized_predicate"])

    def test_a_tlp_crash_that_does_not_come_back_is_not_reduced(self):
        self.assertEqual(seeds_with("POWER(", 2, tlp=True), [1])
        p, summary, findings = self.run_fuzz("tlp", "1:2", FAKE_TLP="1", FAKE_CRASH_ON="POWER(",
                                             FAKE_ONCE=str(self.tmp / "once"))
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual((summary["findings"], summary["not_reproduced"]), (1, 1))
        record = findings["tlp-1"]
        # Run again on the server the crash left dead, the case would fail whatever it held.
        self.assertEqual((record["kind"], record["reproduced"]), ("transport", False))
        self.assertNotIn("minimized", record)

    def test_a_tlp_reduction_keeps_the_kind_of_its_finding(self):
        # Seed 3 partitions on (CEILING((CEIL(a.f)))) <= a.n: with CEILING the server crashes;
        # without it WHERE p drops a row that the unpushed form keeps, which is another finding.
        self.assertIn("(CEILING((CEIL(a.f))))", Generator(3).tlp_case().predicate.to_gql())
        p, summary, findings = self.run_fuzz("tlp", "3:4", FAKE_TLP="1", FAKE_CRASH_ON="CEILING(",
                                             FAKE_TLP_DROP_ON="CEIL(")
        self.assertEqual(p.returncode, 1, p.stderr)
        record = findings["tlp-3"]
        self.assertEqual((record["kind"], record["reproduced"]), ("transport", True))
        self.assertIn("CEILING(", record["minimized_predicate"])

    def test_a_server_that_fails_to_start_stops_the_others_and_fails_the_run(self):
        p, summary, findings = self.run_fuzz("optimization", "1:3", FAKE_OFF_FAILS_TO_START="1")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(len(summary["errors"]), 1)
        self.assertIn("exited on startup", summary["errors"][0])
        self.assertEqual(len(self._server_pids()), 1)  # the folding server, stopped by assert_no_server_left

    def test_an_out_directory_with_results_is_refused(self):
        out = self.tmp / "out"
        p, summary, findings = self.run_fuzz("crash", "1:5", out=out)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((summary["queries"], summary["findings"], summary["errors"]), (4, 0, []))
        before = (out / "summary.json").read_bytes()
        again = subprocess.run([sys.executable, str(FUZZ), "--mode", "crash", "--executable", str(self.fake),
                                "--seeds", "1:5", "--out", str(out)], env=self.env(), capture_output=True, text=True,
                               timeout=60)
        self.assertEqual(again.returncode, 2)
        self.assertIn("already holds", again.stderr)
        self.assertEqual((out / "summary.json").read_bytes(), before)

    def test_a_finding_is_kept_when_its_server_cannot_restart(self):
        p, summary, findings = self.run_fuzz(
            "crash", f"{SEED}:{SEED + 1}", FAKE_CRASH_ON="UPPER(", FAKE_NO_RESTART=str(self.tmp / "no-restart"))
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(summary["findings"], 1)
        self.assertIn("exited on startup", summary["errors"][0])
        record = findings[f"crash-{SEED}"]
        self.assertEqual((record["query"], record["failure"]), (Generator(SEED).query().text, "crash+asan"))
        self.assertNotIn("minimized", record)

    def test_an_empty_seed_range_is_refused(self):
        out = self.tmp / "out"
        p = subprocess.run([sys.executable, str(FUZZ), "--mode", "crash", "--executable", str(self.fake),
                            "--seeds", "5:5", "--out", str(out)], env=self.env(), capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertFalse(out.exists())

    def test_a_zero_timeout_or_worker_count_is_refused(self):
        for flag in ("--timeout", "--workers"):
            with self.subTest(flag=flag):
                out = self.tmp / f"out{flag}"
                p = subprocess.run([sys.executable, str(FUZZ), "--mode", "crash", "--executable", str(self.fake),
                                    "--seeds", "1:5", flag, "0", "--out", str(out)], env=self.env(),
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 2)
                self.assertIn(flag, p.stderr)
                self.assertFalse(out.exists())

    def test_more_workers_than_seeds_start_one_worker_per_seed(self):
        p, summary, findings = self.run_fuzz("crash", "1:3", workers=4)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((summary["queries"], summary["errors"], len(summary["per_worker"])), (2, [], 2))

    def test_a_missing_executable_is_refused(self):
        out = self.tmp / "out"
        p = subprocess.run([sys.executable, str(FUZZ), "--mode", "crash", "--executable", str(self.tmp / "none"),
                            "--seeds", "1:5", "--out", str(out)], env=self.env(), capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--executable", p.stderr)
        self.assertFalse(out.exists())


def _running_with(text: str) -> list[int]:
    """Live processes whose command line contains text: the driver's workers, found by its --out."""
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if text.encode() in (proc / "cmdline").read_bytes() and _alive(int(proc.name)):
                found.append(int(proc.name))
        except OSError:
            continue
    return found


class TerminationTest(FakeCase):
    def test_terminating_the_driver_stops_every_server(self):
        out = self.tmp / "out"
        p = subprocess.Popen([sys.executable, str(FUZZ), "--mode", "crash", "--executable", str(self.fake),
                              "--seeds", "1:2001", "--workers", "2", "--out", str(out)],
                             env=self.env(FAKE_DELAY="0.05"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def kill_workers():
            for pid in _running_with(str(out)):
                os.kill(pid, 9)
            if p.poll() is None:
                p.kill()
            p.wait()

        self.addCleanup(kill_workers)
        deadline = time.monotonic() + 30
        while len(self._server_pids()) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(self._server_pids()), 2)
        time.sleep(0.5)
        p.terminate()  # only the driver, not its process group
        p.wait(timeout=30)
        self.assert_no_server_left(wait=10.0)
        self.assertFalse((out / "summary.json").exists())
        deadline = time.monotonic() + 10
        while _running_with(str(out)) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(_running_with(str(out)), [])

    def test_a_signal_while_the_servers_stop_is_kept_for_after(self):
        self.addCleanup(setattr, fuzz, "_terminating", False)
        self.addCleanup(setattr, fuzz, "_stopping", False)
        fuzz._stopping = True
        fuzz._terminate(15, None)  # does not raise: the stop goes on
        self.assertTrue(fuzz._terminating)
        fuzz._stopping = False
        fuzz._terminate(15, None)  # a second signal does not raise either
        fuzz._terminating = False
        with self.assertRaises(SystemExit):
            fuzz._terminate(15, None)


class ServerDeadlineTest(FakeCase):
    def test_an_answer_that_keeps_trickling_is_a_timeout(self):
        db = self.tmp / "db"
        db.mkdir()
        s = fuzz._Server(self.fake, db, self.tmp / "work", env=self.env(FAKE_DRIBBLE_ON="UPPER(", FAKE_DRIBBLE_SECONDS="8"),
                         query_timeout=1.0, slack=0.5)
        s.start(ready_timeout=20)
        self.addCleanup(s.stop)
        started = time.monotonic()
        o = s.query("RETURN UPPER('a') AS v")
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(o.kind, "timeout")
        self.assertFalse(s.alive())

    def test_a_silent_server_is_killed_after_its_timeout(self):
        db = self.tmp / "db"
        db.mkdir()
        s = fuzz._Server(self.fake, db, self.tmp / "work", env=self.env(FAKE_HANG_ON="UPPER("), query_timeout=1.0)
        s.start(ready_timeout=20)
        self.addCleanup(s.stop)
        self.assertEqual(s.query("RETURN UPPER('a') AS v").kind, "timeout")
        self.assertFalse(s.alive())


class LogWatchTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "server.log"

    def append(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(text)

    def test_counts_only_the_lines_written_since_the_last_look(self):
        self.append("> visitOld\nERROR: AddressSanitizer: old\n")
        watch = fuzz._LogWatch(self.path)
        self.assertEqual(watch.read(), ({}, []))
        self.append("plan\n> visitRoot\nruntime error: x\n")
        counts, lines = watch.read()
        self.assertEqual(counts, {"trace": 1, "ubsan": 1})
        self.assertEqual(lines, ["plan", "> visitRoot", "runtime error: x"])
        self.assertEqual(watch.read(), ({}, []))
        self.append("Initializing GQL Model...\nterminate called after throwing\n")  # a restarted server
        self.assertEqual(watch.read()[0], {"terminate": 1})

    def test_a_line_being_written_waits_unless_the_server_is_gone(self):
        watch = fuzz._LogWatch(self.path)
        self.append("ERROR: AddressSan")
        self.assertEqual(watch.read(), ({}, []))
        self.append("itizer: SEGV\nnext")
        self.assertEqual(watch.read()[0], {"asan": 1})
        self.append(" FATAL SIGNAL 11")
        self.assertEqual(watch.read(final=True), ({"fatal_signal": 1}, ["next FATAL SIGNAL 11"]))
        self.assertEqual(watch.read(final=True), ({}, []))

    def test_skip_moves_past_what_is_there(self):
        watch = fuzz._LogWatch(self.path)
        self.append("ERROR: AddressSanitizer: during a reduction\n")
        watch.skip()
        self.append("fine\n")
        self.assertEqual(watch.read(), ({}, ["fine"]))

    def test_the_report_starts_at_the_first_fatal_line(self):
        lines = ["plan"] * 300 + ["==1==ERROR: AddressSanitizer: heap-use-after-free", "#0 frame"] + ["shadow"] * 500
        report = fuzz._report(lines).split("\n")
        self.assertEqual(report[:2], ["==1==ERROR: AddressSanitizer: heap-use-after-free", "#0 frame"])
        self.assertEqual(len(report), fuzz.REPORT_LINES)


class ReduceTest(unittest.TestCase):
    def query(self) -> GenQuery:
        trim = Node("TRIM({0})", [Node("a.s", type="str", reads_data=True)], type="str")
        upper = Node("UPPER({0})", [trim], type="str")
        return GenQuery("MATCH (a:A) RETURN {0} AS v0", [Node("{0} || {1}", [upper, Node("'x'", type="str")], type="str")],
                        "match_return")

    def test_a_failure_that_does_not_come_back_is_not_reduced(self):
        calls = []
        record: dict = {}
        self.assertIsNone(fuzz._reduce(self.query(), lambda c: calls.append(c.text) or False, record))
        self.assertEqual(len(calls), 1)
        self.assertFalse(record["reproduced"])
        self.assertIn("did not", record["note"])

    def test_a_reduction_stops_at_its_time_limit(self):
        calls = Counter()

        def slow(c: GenQuery) -> bool:
            calls["n"] += 1
            time.sleep(0.1)
            return "UPPER(" in c.text

        record: dict = {}
        reduced = fuzz._reduce(self.query(), slow, record, seconds=0.25)
        self.assertTrue(record["reproduced"])
        self.assertTrue(record["reduction"]["stopped_by_time"])
        self.assertLessEqual(calls["n"], 4)
        self.assertIn("UPPER(", reduced.text)

    def test_minimize_stays_within_its_budget_and_leaves_the_query_alone(self):
        q = self.query()
        before = q.text
        calls = Counter()

        def always(c: GenQuery) -> bool:
            calls["n"] += 1
            return True

        minimize(q, always, budget=3)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(q.text, before)


if __name__ == "__main__":
    unittest.main()
