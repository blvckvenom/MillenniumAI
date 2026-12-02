from __future__ import annotations

import http.client
import os
import socket
import subprocess
import sys
import time
from io import SEEK_END, TextIOWrapper
from pathlib import Path
from subprocess import Popen
from typing import NoReturn

from .logging import Level, log
from .options import (
    CRASH_WAIT,
    CWD,
    HOST,
    PORT,
    QUERY_TIMEOUT,
    SERVER_LOGS_DIR,
    SLEEP_DELAY,
    STARTUP_TIMEOUT,
    TEST_SUITE_DIR,
    TESTING_DBS_DIR,
    TIMEOUT,
)
from .types import ExecutionStats, QueryTransportException, ServerCrashedException, Test

# Reports of undefined behaviour that a known, justified cause makes harmless.
# Each entry carries its reason; the file exists only while one is needed.
UBSAN_SUPPRESSIONS = CWD / "tests/gql/scripts/ubsan.supp"


def ubsan_options(suppressions: Path = UBSAN_SUPPRESSIONS) -> str:
    """UBSAN_OPTIONS for the Debug server: stop at the first report, except the suppressed ones."""
    options = "halt_on_error=1:print_stacktrace=1"
    if suppressions.is_file():
        options += f":suppressions={suppressions}"
    return options


def create_db(executable: Path, gql_file: Path):
    if not gql_file.is_file():
        log(Level.ERROR, f"File not found {gql_file}")
        sys.exit(1)

    db_dir = TESTING_DBS_DIR / gql_file.with_suffix("").relative_to(TEST_SUITE_DIR)

    if db_dir.exists():
        log(Level.WARNING, f'Database "{db_dir.relative_to(TESTING_DBS_DIR)}" already exists')
    else:
        cmd: list[str] = [str(executable), "import", str(gql_file), str(db_dir)]

        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log(Level.DEBUG, f'Database "{db_dir}" created')

    return db_dir


__log_file: TextIOWrapper | None = None

# Lines of the server log shown when the server fails to start.
STARTUP_LOG_TAIL = 20


def log_server_output(log_file: TextIOWrapper, level: Level = Level.SERVER_LOG, last: int | None = None) -> None:
    """Logs what the server wrote to its log file, or only its last lines."""
    log_file.flush()
    log_file.seek(0)
    lines = log_file.readlines()
    log_file.seek(0, SEEK_END)
    for line in lines[-last:] if last else lines:
        log(level, "SERVER:", line.strip())


def _fail_to_start(log_file: TextIOWrapper, reason: str) -> NoReturn:
    log(Level.ERROR, reason)
    log_server_output(log_file, Level.ERROR, last=STARTUP_LOG_TAIL)
    sys.exit(1)


def start_server(executable: Path, db_dir: Path):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    address = (HOST, PORT)

    # Check if port is already in use
    if sock.connect_ex(address) == 0:
        log(Level.ERROR, f"Port {PORT} is already in use")
        sys.exit(1)

    global __log_file

    if __log_file is not None:
        __log_file.close()
        __log_file = None

    log_path = SERVER_LOGS_DIR / db_dir.with_suffix(".log").relative_to(TESTING_DBS_DIR)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.touch()

    # Nothing guarantees that the server writes UTF-8, and reading its log back
    # after a crash must not stop the run.
    __log_file = log_path.open(mode="a+", encoding="utf-8", errors="replace")

    cmd: list[str] = [str(executable), "server", str(db_dir), "--timeout", str(TIMEOUT), "--port", str(PORT)]

    env = dict(os.environ)
    # The Debug build only prints UBSan reports unless told to stop. Stopping
    # turns undefined behaviour into a server crash that the harness counts.
    env.setdefault("UBSAN_OPTIONS", ubsan_options())
    server_process = subprocess.Popen(cmd, stdout=__log_file, stderr=__log_file, env=env)

    # Wait for server initialization
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while sock.connect_ex(address) != 0:
        # We have to close and recreate the socket because it is not specified
        # what happens if connect fails. On Linux the socket can continue to be
        # used. On macOS, however, the socket is in an unusable state.
        sock.close()
        if server_process.poll() is not None:
            code = server_process.returncode
            _fail_to_start(__log_file, f"Server exited with code {code} before listening on port {PORT}")
        if time.monotonic() > deadline:
            kill_server(server_process)
            _fail_to_start(__log_file, f"Server was not listening on port {PORT} after {STARTUP_TIMEOUT} s")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        time.sleep(SLEEP_DELAY)
    sock.close()

    log(Level.BEGIN, f'SERVER STARTED: "{db_dir.relative_to(CWD)}"')
    return server_process, __log_file


def kill_server(server_process: Popen[bytes]):
    server_process.kill()
    server_process.wait()
    log(Level.END, "SERVER KILLED")


def _server_exited(server: Popen[bytes] | None, wait: float) -> bool:
    if server is None:
        return False
    try:
        server.wait(timeout=wait)
        return True
    except subprocess.TimeoutExpired:
        return False


def post_query(query_str: str) -> tuple[int, str]:
    """Sends one query and returns its HTTP status and body.

    Raises OSError (a timeout included) or http.client.HTTPException when the transport fails.
    """
    conn = http.client.HTTPConnection(HOST, PORT, timeout=QUERY_TIMEOUT)
    try:
        conn.request("POST", "/", headers={"Accept": "text/csv"}, body=query_str.encode("utf-8"))
        response = conn.getresponse()
        return response.getcode(), response.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def probe_alive(server: Popen[bytes] | None) -> bool:
    if server is not None and server.poll() is not None:
        return False
    try:
        status, _ = post_query("RETURN 1")
    except (OSError, http.client.HTTPException):
        return False
    return status == 200


def execute_query(server: Popen[bytes] | None, test: Test, stats: ExecutionStats) -> str | int:
    """Returns the body of a 200 answer, or the HTTP status of any other answer.

    Raises ServerCrashedException when the server process died, and QueryTransportException when
    the request failed or timed out while the process stayed up.
    """
    with test.query.open(encoding="utf-8") as file:
        query_str = file.read()

    log(Level.DEBUG, f"query_string: {query_str}")

    try:
        status, body = post_query(query_str)
    except (OSError, http.client.HTTPException) as exc:
        if _server_exited(server, CRASH_WAIT):
            stats.error += 1
            log(Level.ERROR, str(test), f"Server crashed ({type(exc).__name__})")
            raise ServerCrashedException from exc
        raise QueryTransportException(f"{type(exc).__name__}: {exc}") from exc

    if server is not None and server.poll() is not None:
        stats.error += 1
        log(Level.ERROR, str(test), "Server crashed")
        raise ServerCrashedException

    if status != 200:
        return status
    return body
