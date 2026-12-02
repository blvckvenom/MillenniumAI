"""SPARQL updates over data an HNSW index covers, against a real server."""
from __future__ import annotations

import http.client
import os
import random
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

import server as srv

ROOT = Path(__file__).resolve().parents[3]
TENSOR = "https://mdb.imfd.cl/type#tensorFloat"
DATA = "".join([
    f'<http://x/e1> <http://x/v> "[1.0, 0.0, 0.0]"^^<{TENSOR}> .\n',
    f'<http://x/e2> <http://x/v> "[0.0, 1.0, 0.0]"^^<{TENSOR}> .\n',
    f'<http://x/e3> <http://x/v> "[0.0, 0.0, 1.0]"^^<{TENSOR}> .\n',
    # Under the indexed predicate but not in the index: not a tensor, and a tensor of 2 values.
    '<http://x/e4> <http://x/v> "not a tensor" .\n',
    f'<http://x/e5> <http://x/v> "[1.0, 1.0]"^^<{TENSOR}> .\n',
])
CREATE_INDEX = ('CREATE HNSW INDEX "idx" WITH { "predicate" = <http://x/v>, "dimension" = 3, '
                '"maxCandidates" = 16, "maxEdges" = 8, "metric" = "euclideanDistance" }')


def nearest(tensor: str, k: int) -> str:
    return (f'SELECT ?x WHERE {{ HNSW_TOP_K("idx", "{tensor}"^^<{TENSOR}>, {k}, 16) AS (?x, ?d) }} '
            f'ORDER BY ?x')


def send_update(port: int, text: str) -> tuple[int | None, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/update", headers={"Content-Type": "application/sparql-update"},
                     body=text.encode("utf-8"))
        response = conn.getresponse()
        return response.getcode(), response.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()


def new_database(exe: Path, data: str) -> tuple[Path, Path]:
    base = ROOT / "tests/gql/tmp/robustness"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=base))
    source = root / "data.ttl"
    source.write_text(data)
    srv.import_db(exe, source, root / "db")
    return root, root / "db"


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class HnswRemovalTest(unittest.TestCase):
    # An HNSW index holds the tensors of its dimension under its predicate and nothing else, but a
    # deleted triple of that predicate was always removed from it: for an object the index never
    # held, the lookup came back empty and was dereferenced. A Debug server stopped on the
    # assertion, a Release one died of SIGSEGV, on one DELETE DATA that any client may send when
    # the server has no admin user.
    def test_deleting_what_the_index_never_held_leaves_the_server_and_the_index_working(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        root, db = new_database(exe, DATA)
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            created = send_update(server.port, CREATE_INDEX)
            deleted = [send_update(server.port, f"DELETE DATA {{ {triple} }}") for triple in (
                '<http://x/e4> <http://x/v> "not a tensor"',
                f'<http://x/e5> <http://x/v> "[1.0, 1.0]"^^<{TENSOR}>',
            )]
            alive = server.alive()
            left = server.query("SELECT ?s WHERE { ?s <http://x/v> ?o } ORDER BY ?s") if alive else None
            near = server.query(nearest("[1.0, 0.0, 0.0]", 3)) if alive else None
        finally:
            server.stop()
        self.assertEqual(created[0], 204, created)
        self.assertTrue(alive, server.log_path.read_text(errors="replace")[-2000:])
        self.assertEqual(deleted, [(204, ""), (204, "")])
        self.assertEqual(left.rows, [["<http://x/e1>"], ["<http://x/e2>"], ["<http://x/e3>"]], left)
        self.assertEqual(near.rows, [["<http://x/e1>"], ["<http://x/e2>"], ["<http://x/e3>"]], near)
        shutil.rmtree(root)


# An index whose name is longer than a file name may be: its directory cannot be made, so the
# update fails at its last operation, after the others ran.
FAILING_CREATE = CREATE_INDEX.replace('"idx"', '"' + "n" * 300 + '"')
PATH = ("SELECT ?o WHERE { <http://x/a> <http://x/p>+ ?o } ORDER BY ?o",
        [["<http://x/b>"], ["<http://x/c>"]])
TAGGED = '<http://x/s> <http://x/q> "w"@zz . <http://x/s> <http://x/q> "d"^^<http://x/dt>'
TAGS = ('SELECT (COUNT(*) AS ?n) WHERE { <http://x/s> <http://x/q> ?o '
        'FILTER(LANG(?o) = "zz" || DATATYPE(?o) = <http://x/dt>) }')


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class RdfUpdateRollbackTest(unittest.TestCase):
    # An update that fails is rolled back: its scope is not committed, so its triples, strings and
    # tensors are undone. But the update had already changed what lives in memory beside them: the
    # catalog's counts (a triples_count of 0 empties every path query) and its new language and
    # datatype tags, saved at shutdown, and the HNSW index, which kept the entries of the deleted
    # and inserted triples, the inserted one pointing at a tensor that the rollback undid. These
    # change now only when the update commits.
    def start(self, exe: Path, db: Path, work: Path) -> srv.MdbServer:
        server = srv.MdbServer(exe, db, work, env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        return server

    def test_a_failed_update_leaves_the_catalog_as_it_was(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        root, db = new_database(exe, "<http://x/a> <http://x/p> <http://x/b> .\n"
                                     "<http://x/b> <http://x/p> <http://x/c> .\n")
        catalog = (db / "catalog.dat").read_bytes()
        server = self.start(exe, db, root / "server1")
        try:
            failed = send_update(server.port, " ; ".join([
                "DELETE DATA { <http://x/a> <http://x/p> <http://x/b> . <http://x/b> <http://x/p> <http://x/c> }",
                f"INSERT DATA {{ {TAGGED} }}",
                f"DELETE DATA {{ {TAGGED} }}",
                FAILING_CREATE,
            ]))
            path = server.query(PATH[0])
        finally:
            server.stop()
        saved = (db / "catalog.dat").read_bytes()
        server = self.start(exe, db, root / "server2")
        try:
            path_after_restart = server.query(PATH[0])
            # A commit still applies what its update changes: counts and tags.
            committed = send_update(server.port, f"INSERT DATA {{ {TAGGED} }}")
            tags = server.query(TAGS)
        finally:
            server.stop()
        server = self.start(exe, db, root / "server3")
        try:
            tags_after_restart = server.query(TAGS)
            path_at_last = server.query(PATH[0])
        finally:
            server.stop()
        self.assertEqual(failed[0], 500, failed)
        self.assertEqual(path.rows, PATH[1], path)
        self.assertEqual(saved, catalog, "the catalog saved at shutdown changed")
        self.assertEqual(path_after_restart.rows, PATH[1], path_after_restart)
        self.assertEqual(committed, (204, ""))
        self.assertEqual(tags.rows, [["2"]], tags)
        self.assertEqual(tags_after_restart.rows, [["2"]], tags_after_restart)
        self.assertEqual(path_at_last.rows, PATH[1], path_at_last)
        shutil.rmtree(root)

    def test_a_failed_update_leaves_the_hnsw_index_as_it_was(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        root, db = new_database(exe, DATA)
        server = self.start(exe, db, root / "server1")
        try:
            created = send_update(server.port, CREATE_INDEX)
            failed = send_update(server.port, " ; ".join([
                f'DELETE DATA {{ <http://x/e1> <http://x/v> "[1.0, 0.0, 0.0]"^^<{TENSOR}> }}',
                f'INSERT DATA {{ <http://x/n> <http://x/v> "[0.9, 0.0, 0.0]"^^<{TENSOR}> }}',
                FAILING_CREATE,
            ]))
            near = server.query(nearest("[1.0, 0.0, 0.0]", 3))
            # An index created by an update that commits covers the triples of the whole update,
            # those written after the CREATE included.
            both = send_update(server.port, " ; ".join([
                CREATE_INDEX.replace('"idx"', '"idx2"'),
                f'INSERT DATA {{ <http://x/m> <http://x/v> "[0.0, 0.0, 0.9]"^^<{TENSOR}> }}',
            ]))
            near_new = server.query(nearest("[0.0, 0.0, 1.0]", 2).replace('"idx"', '"idx2"'))
            # Created at the commit, the second index of a name would replace the first.
            twice = send_update(server.port, " ; ".join([CREATE_INDEX.replace('"idx"', '"idx3"')] * 2))
        finally:
            server.stop()
        server = self.start(exe, db, root / "server2")
        try:
            near_after_restart = server.query(nearest("[1.0, 0.0, 0.0]", 4))
        finally:
            server.stop()
        self.assertEqual(created, (204, ""))
        self.assertEqual(failed[0], 500, failed)
        self.assertEqual(near.rows, [["<http://x/e1>"], ["<http://x/e2>"], ["<http://x/e3>"]], near)
        self.assertEqual(both, (204, ""))
        self.assertEqual(near_new.rows, [["<http://x/e3>"], ["<http://x/m>"]], near_new)
        self.assertEqual(twice[0], 400, twice)
        self.assertIn('HNSW index "idx3" is created twice in this update', twice[1])
        self.assertEqual(near_after_restart.rows,
                         [["<http://x/e1>"], ["<http://x/e2>"], ["<http://x/e3>"], ["<http://x/m>"]],
                         near_after_restart)
        shutil.rmtree(root)


def many_tensors(count: int, dimension: int) -> str:
    rnd = random.Random(7)
    return "".join(
        f'<http://x/e{i}> <http://x/v> "[{", ".join(f"{rnd.random():.4f}" for _ in range(dimension))}]"'
        f"^^<{TENSOR}> .\n"
        for i in range(count)
    )


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class HnswCreationVisibilityTest(unittest.TestCase):
    # The indexes an update creates were registered before it committed, so a query could find
    # one and keep a raw pointer to it while it searched, and an update that then failed dropped
    # and freed it under that query: a heap use after free, and a server that died on the next
    # update. Now such an index is built and written to its folder before the commit, registered
    # only by the commit, and a failed update removes nothing but that folder.
    DIMENSION = 16
    ROUNDS = 3

    def test_an_index_of_a_failed_update_is_never_seen_and_never_freed_under_a_reader(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        root, db = new_database(exe, many_tensors(2000, self.DIMENSION))
        create = (CREATE_INDEX.replace('"idx"', '"a"')
                  .replace('"dimension" = 3', f'"dimension" = {self.DIMENSION}'))
        failing = create + " ; " + create.replace('"a"', '"' + "n" * 300 + '"')
        target = "[" + ", ".join("0.5" for _ in range(self.DIMENSION)) + "]"
        search = f'SELECT ?x ?d WHERE {{ HNSW_TOP_K("a", "{target}"^^<{TENSOR}>, 100, 400) AS (?x, ?d) }}'
        server = srv.MdbServer(exe, db, root / "server", env=srv.sanitizer_env(), endpoint="sparql",
                               threads=6)
        server.start()
        stop = threading.Event()
        lock = threading.Lock()
        seen: dict[str, int] = {"rows": 0, "empty": 0, "other": 0}

        def reader() -> None:
            while not stop.is_set():
                outcome = server.query(search, timeout=60)
                with lock:
                    if outcome.kind == "result":
                        seen["rows" if outcome.rows else "empty"] += 1
                    else:
                        seen["other"] += 1
                if outcome.kind == "crash":
                    stop.set()

        readers = [threading.Thread(target=reader) for _ in range(4)]
        for thread in readers:
            thread.start()
        try:
            failed = []
            for _ in range(self.ROUNDS):
                failed.append(send_update(server.port, failing)[0])
                if not server.alive():
                    break
            folder_left = (db / "hnsw_index" / "a").exists()
            with lock:
                while_failing = dict(seen)
            created = send_update(server.port, create)
            found = server.query(search) if server.alive() else None
        finally:
            stop.set()
            for thread in readers:
                thread.join()
            server.stop()
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        fatal = srv.scan_log(server.log_path)
        self.assertEqual(failed, [500] * self.ROUNDS, log[-3000:])
        self.assertEqual(fatal, dict.fromkeys(fatal, 0), log[-3000:])
        # Readers ran during every failed update and never found the index it created.
        self.assertGreater(while_failing["empty"], 0, while_failing)
        self.assertEqual((while_failing["rows"], while_failing["other"]), (0, 0), while_failing)
        self.assertFalse(folder_left, "the folder of the index of a failed update was left")
        self.assertEqual(created, (204, ""))
        self.assertEqual((found.kind, len(found.rows)), ("result", 100), found)
        shutil.rmtree(root)


TEXT_DATA = '<http://x/s1> <http://x/q> "hello world" .\n<http://x/s2> <http://x/q> "other words" .\n'
CREATE_TEXT = ('CREATE TEXT INDEX "t" WITH { "predicate" = <http://x/q>, "normalization" = "identity", '
               '"tokenization" = "wsSplitPunc" }')


def text_search(name: str, word: str) -> str:
    return f'SELECT ?s WHERE {{ TEXT_SEARCH("{name}", "{word}") AS (?s, ?o) }} ORDER BY ?s'


@unittest.skipUnless(os.environ.get("MDB_TEST_EXECUTABLE"), "set MDB_TEST_EXECUTABLE to a built mdb")
class TextIndexCreationTest(unittest.TestCase):
    # A text index lives in versioned pages, which a failed update rolls back, but it was
    # registered in the catalog as soon as it was built. An update that created one and then
    # failed left a registered index over pages that no longer held it: it found nothing, could
    # not be created again ("already exists"), and every later insertion under its predicate
    # failed with a 500. A text index is now built as the last step before the commit, after
    # everything that can still fail, and an update creates one at most.
    def test_a_failed_update_leaves_no_text_index_behind(self):
        exe = Path(os.environ["MDB_TEST_EXECUTABLE"])
        root, db = new_database(exe, TEXT_DATA)
        server = srv.MdbServer(exe, db, root / "server1", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            failed = send_update(server.port, f"{CREATE_TEXT} ; {FAILING_CREATE}")
            inserted = send_update(server.port, 'INSERT DATA { <http://x/s3> <http://x/q> "hello again" }')
            created = send_update(server.port, CREATE_TEXT)
            found = server.query(text_search("t", "hello"))
            two = send_update(server.port, " ; ".join([CREATE_TEXT.replace('"t"', '"t2"'),
                                                       CREATE_TEXT.replace('"t"', '"t3"')]))
            # Built at the commit, the index covers the triples of the whole update.
            together = send_update(server.port, CREATE_TEXT.replace('"t"', '"t4"')
                                   + ' ; INSERT DATA { <http://x/s4> <http://x/q> "hello there" }')
            found_together = server.query(text_search("t4", "hello"))
        finally:
            server.stop()
        server = srv.MdbServer(exe, db, root / "server2", env=srv.sanitizer_env(), endpoint="sparql")
        server.start()
        try:
            found_after_restart = server.query(text_search("t", "hello"))
        finally:
            server.stop()
        self.assertEqual(failed[0], 500, failed)
        self.assertEqual(inserted, (204, ""))
        self.assertEqual(created, (204, ""))
        self.assertEqual(found.rows, [["<http://x/s1>"], ["<http://x/s3>"]], found)
        self.assertEqual(two[0], 400, two)
        self.assertIn("at most one text index", two[1])
        self.assertEqual(together, (204, ""))
        self.assertEqual(found_together.rows, [["<http://x/s1>"], ["<http://x/s3>"], ["<http://x/s4>"]],
                         found_together)
        # "t" also took the triple the last update inserted under its predicate.
        self.assertEqual(found_after_restart.rows, [["<http://x/s1>"], ["<http://x/s3>"], ["<http://x/s4>"]],
                         found_after_restart)
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
