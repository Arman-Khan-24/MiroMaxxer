#!/usr/bin/env bash
set -euo pipefail
# Serial gate shared by all worktrees. Caller supplies a command and arguments.
exec 9>/tmp/micromaxxer-v05-heavy.lock
flock -n 9 || { echo 'Another MicroMaxxer heavy task holds the execution slot' >&2; exit 1; }
available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
(( available >= 1048576 )) || { echo 'Less than 1 GiB available; refusing heavy task' >&2; exit 1; }
if pgrep -x 'llama-server|llama-cli|ollama' >/dev/null; then
 echo 'Existing model backend detected; refusing heavy task' >&2; exit 1
fi
limit=${MMX_TEST_MEMORY_MAX:-768M}
unit="mmx-v05-$(date +%s)-$$"
echo "Safety gate: MemAvailable=${available} KiB; MemoryMax=$limit; swap disabled"
systemd-run --user --wait --pipe --collect --unit="$unit" \
 -p "WorkingDirectory=$PWD" -p "MemoryMax=$limit" -p MemorySwapMax=0 \
 -p Nice=10 -p RuntimeMaxSec=900 /usr/bin/env "PATH=$PATH" "$@"
