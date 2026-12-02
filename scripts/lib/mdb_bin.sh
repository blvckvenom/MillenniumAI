#!/usr/bin/env bash
# mdb_bin.sh: picks the mdb binary for a script, sourced right after REPO is set.
#
#   REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
#   . "$REPO/scripts/lib/mdb_bin.sh"      # sets MDB
#
# The binary is MDB_BIN when it is passed and "$REPO/build/Release/bin/mdb" when
# it is not. A MDB_BIN that is not an executable file stops the calling script at
# once, instead of letting a later import or server start fail with a message
# about something else. MDB_HOME takes no part: the checkout a script works on is
# the one that holds it (scripts/check_mdb_home.sh keeps it that way).
#
# Sourced, never run: the exit below ends the calling script on purpose.

MDB="${MDB_BIN:-$REPO/build/Release/bin/mdb}"
if [ -n "${MDB_BIN:-}" ] && ! { [ -f "$MDB_BIN" ] && [ -x "$MDB_BIN" ]; }; then
  echo "${0##*/}: MDB_BIN is set but is not an executable file: $MDB_BIN" >&2
  exit 1
fi
