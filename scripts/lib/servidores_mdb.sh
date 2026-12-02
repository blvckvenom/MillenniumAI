#!/usr/bin/env bash
# servidores_mdb.sh: helpers to find running MillenniumDB servers, and other processes, by name and
# by their exact argument vector. Source it, do not run it.
#
# pgrep -f and pkill -f match a regular expression against the whole command line joined by
# spaces, so any process that carries the same words is a candidate: a shell running a loop, an
# editor, a grep, another session, another user's job. Every helper here selects by process name
# (pgrep -x) or by owner or parent first, and then decides from /proc/<pid>/cmdline read as an
# array of words, comparing whole words, plain prefixes or resolved paths, never a regular
# expression over the joined line. Each helper prints one pid per line, prints nothing when
# nothing matches and returns 0, so `for p in $(helper ...)` and `[ -n "$(helper ...)" ]` work
# under set -euo pipefail. The file needs nothing else: scripts that copy it alone keep working.

# pids_where [--mine] [--name <name>] [--parent <pid>] <test> [args...]: pids of the processes
# that pgrep selects by name (-x <name>: the whole name, which pgrep reads as an extended regular
# expression, so 'python[0-9.]*' covers python, python3 and python3.12), by owner (--mine: the
# caller's user) and by parent (-P <pid>), and whose argument vector passes `<test> [args...]`.
# The test runs once per candidate with the vector in the array ARGV, read from
# /proc/<pid>/cmdline (ARGV[0] is the program as it was started), and the pid in ARGV_PID. At
# least one of --name, --mine and --parent is required, because without them every process on the
# machine would be a candidate. The calling shell, and the subshell that runs the helper inside a
# $(...), are never selected. A process that ends while it is being read is skipped.
pids_where() {
  local mine=0 name="" parent="" pid ARGV_PID
  local -a sel=() ARGV=()
  while [ $# -gt 0 ]; do
    case $1 in
      --mine) mine=1; shift ;;
      --name) [ $# -ge 2 ] || break; name=$2; shift 2 ;;
      --parent) [ $# -ge 2 ] || break; parent=$2; shift 2 ;;
      *) break ;;
    esac
  done
  case ${1-} in --mine|--name|--parent|'') set -- ;; esac
  if [ $# -eq 0 ] || { [ -z "$name" ] && [ "$mine" = 0 ] && [ -z "$parent" ]; }; then
    echo "pids_where: usage: pids_where [--mine] [--name <name>] [--parent <pid>] <test> [args...]" >&2
    return 2
  fi
  [ -n "$name" ] && sel+=(-x "$name")
  [ "$mine" = 1 ] && sel+=(-u "$(id -u)")
  [ -n "$parent" ] && sel+=(-P "$parent")
  for pid in $(pgrep "${sel[@]}" 2>/dev/null || true); do
    if [ "$pid" = "$$" ] || [ "$pid" = "$BASHPID" ]; then continue; fi
    mapfile -d '' -t ARGV 2>/dev/null <"/proc/$pid/cmdline" || continue
    [ "${#ARGV[@]}" -gt 0 ] || continue
    ARGV_PID=$pid
    if "$@"; then echo "$pid"; fi
  done
  return 0
}

# argv_has <word>...: test for pids_where. Some word of ARGV after ARGV[0] is one of the <word>s,
# compared as whole strings.
argv_has() {
  local a w
  for a in "${ARGV[@]:1}"; do
    for w in "$@"; do [ "$a" = "$w" ] && return 0; done
  done
  return 1
}

# argv_at <index> <word>: test for pids_where. ARGV[<index>] is exactly <word>.
argv_at() {
  [ "$1" -lt "${#ARGV[@]}" ] && [ "${ARGV[$1]}" = "$2" ]
}

# argv_has_prefix <prefix>: test for pids_where. Some word of ARGV after ARGV[0] begins with
# <prefix>, compared as plain text: no character of <prefix> is a pattern.
argv_has_prefix() {
  local a
  for a in "${ARGV[@]:1}"; do
    [ "${a:0:${#1}}" = "$1" ] && return 0
  done
  return 1
}

# argv_has_basename <name>...: test for pids_where. Some word of ARGV after ARGV[0] is a path whose
# last component is one of the <name>s (train.py and /x/train.py both have the name train.py).
argv_has_basename() {
  local a w
  for a in "${ARGV[@]:1}"; do
    for w in "$@"; do [ "${a##*/}" = "$w" ] && return 0; done
  done
  return 1
}

# argv_has_under <dir>: test for pids_where. Some word of ARGV, ARGV[0] included, is <dir> or a
# path below it, by itself or as the value of an option written -name=<path>. <dir>2 and
# <dir>.old are not below <dir>. Trailing slashes of <dir> are ignored. An empty <dir> and the
# root (/, //) are refused and match nothing: every absolute path is below them, so a loop that
# signals the selection would reach every process of the caller.
argv_has_under() {
  local d=${1%"${1##*[!/]}"} a
  [ -n "$d" ] || return 1
  for a in "${ARGV[@]}"; do
    case $a in -*=*) a=${a#*=} ;; esac
    if [ "$a" = "$d" ] || [ "${a:0:${#d}+1}" = "$d/" ]; then return 0; fi
  done
  return 1
}

# argv_ends_with <word>...: test for pids_where. The last words of ARGV are exactly the <word>s,
# in that order (for `bash run.sh c1`, and for the `timeout 300 bash run.sh c1` that started it).
argv_ends_with() {
  local n=$# k=${#ARGV[@]} i=0 w
  [ "$k" -ge "$n" ] || return 1
  for w in "$@"; do
    [ "${ARGV[k - n + i]}" = "$w" ] || return 1
    i=$((i + 1))
  done
  return 0
}

# mdb_server_args: test for pids_where. ARGV is an mdb server: its subcommand, ARGV[1], is
# `server`. It leaves the database directory as written in MDB_SERVER_DB and the port as written
# in MDB_SERVER_PORT (empty when the command line names none), reading the words the way mdb does:
# a word that starts with - is an option and the next word is its value, unless the value follows
# a = in the same word (--port=7878, -p=7878); the one word that is neither is the database
# directory; when the port is given twice the last one counts. Callers that only need the test
# should declare both variables local.
mdb_server_args() {
  local i=2 w
  MDB_SERVER_DB=""; MDB_SERVER_PORT=""
  [ "${ARGV[1]-}" = server ] || return 1
  while [ "$i" -lt "${#ARGV[@]}" ]; do
    w=${ARGV[i]}
    case $w in
      -p=*|--port=*) MDB_SERVER_PORT=${w#*=} ;;
      -*=*) ;;
      -p|--port) MDB_SERVER_PORT=${ARGV[i + 1]-}; i=$((i + 1)) ;;
      -*) i=$((i + 1)) ;;
      *) [ -n "$MDB_SERVER_DB" ] || MDB_SERVER_DB=$w ;;
    esac
    i=$((i + 1))
  done
  return 0
}

# mdb_server_on_port <port>: test for pids_where. ARGV is an mdb server whose -p (or --port)
# value is exactly <port>. A server started without a port is never on <port>.
mdb_server_on_port() {
  local MDB_SERVER_DB MDB_SERVER_PORT
  mdb_server_args && [ -n "$MDB_SERVER_PORT" ] && [ "$MDB_SERVER_PORT" = "$1" ]
}

# mdb_server_on_db <dir>: test for pids_where. ARGV is an mdb server whose database directory is
# <dir>: both paths are resolved (symbolic links, . and ..) before they are compared, <dir>
# against the caller's working directory and a relative directory of the server against the
# server's own. When that working directory cannot be read (a process of another user), the
# server's relative directory is compared as written. <dir>2 and <dir>/sub are other databases.
mdb_server_on_db() {
  local MDB_SERVER_DB MDB_SERVER_PORT want have cwd
  mdb_server_args && [ -n "$MDB_SERVER_DB" ] || return 1
  want=$(realpath -m -- "$1") || return 1
  have=$MDB_SERVER_DB
  if [ "${have:0:1}" != / ]; then
    if ! cwd=$(readlink "/proc/$ARGV_PID/cwd" 2>/dev/null); then
      [ "$have" = "$1" ]
      return
    fi
    have=$cwd/$have
  fi
  have=$(realpath -m -- "$have") || return 1
  [ "$have" = "$want" ]
}

# The three server helpers below take --mine as their first argument to list only the servers of
# the caller's user (pgrep -u). A loop that signals the servers it finds passes it, so that a
# server of another user is never selected, also under sudo, where the signal would reach it.
# Waits and checks leave it out: a server of another user holds a port or a database just the same.

# stale_servers [--mine] <port>: pids of the MillenniumDB servers listening on <port>. pgrep -x mdb
# selects by process name, so a shell, an editor or a grep that merely carries the same words
# in its command line is never a candidate; /proc/<pid>/cmdline then has to say that the
# subcommand is `server` and that its -p (or --port) value is exactly <port>.
stale_servers() {
  local mine=""
  if [ "${1-}" = --mine ]; then mine=1; shift; fi
  pids_where ${mine:+--mine} --name mdb mdb_server_on_port "$1"
}

# all_servers [--mine]: pids of every MillenniumDB server, on any port and database: the
# processes named mdb whose subcommand is `server`. An `mdb import` or `mdb cli` is not a server.
all_servers() {
  local mine=""
  if [ "${1-}" = --mine ]; then mine=1; shift; fi
  pids_where ${mine:+--mine} --name mdb mdb_server_args
}

# db_servers [--mine] <dir>: pids of the MillenniumDB servers whose database directory is <dir>,
# compared as resolved paths (see mdb_server_on_db), on any port.
db_servers() {
  local mine=""
  if [ "${1-}" = --mine ]; then mine=1; shift; fi
  pids_where ${mine:+--mine} --name mdb mdb_server_on_db "$1"
}

# neo4j_processes: pids of the Neo4j JVMs: processes named java with a word that begins with
# org.neo4j. (the launcher org.neo4j.server.startup.Neo4jBoot and the server it starts).
neo4j_processes() {
  pids_where --name java argv_has_prefix org.neo4j.
}

# describe_pids <pid>...: one line per pid that is still running, the pid and its argument vector
# joined by single spaces, the format pgrep -a prints. For messages only, never to be parsed.
describe_pids() {
  local pid IFS=' '
  local -a a
  for pid in "$@"; do
    mapfile -d '' -t a 2>/dev/null <"/proc/$pid/cmdline" || continue
    [ "${#a[@]}" -gt 0 ] && printf '%s %s\n' "$pid" "${a[*]}"
  done
  return 0
}
