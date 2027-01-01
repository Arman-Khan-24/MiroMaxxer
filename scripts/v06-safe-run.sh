#!/usr/bin/env bash
set -euo pipefail
# Serial gate shared by all v0.6 heavy tasks. Caller supplies a command and args.
exec 9>/tmp/micromaxxer-v06-heavy.lock
flock -n 9 || { echo 'Another MicroMaxxer heavy task holds the execution slot' >&2; exit 1; }
available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
(( available >= 1048576 )) || { echo 'Less than 1 GiB available; refusing heavy task' >&2; exit 1; }
if pgrep -x 'llama-server|llama-cli|ollama' >/dev/null; then
 echo 'Existing model backend detected; refusing heavy task' >&2; exit 1
fi
limit=${MMX_TEST_MEMORY_MAX:-384M}
unit="mmx-v06-$(date +%s)-$$"
# Optional cgroup v2 protection properties (passed through to systemd-run).
# Note: effective low/min protection is capped by ancestors; on this host the
# user service's parent slices have low/min 0, so these do not shield model
# page cache from global reclaim without host-level changes.
protect_prop=()
if [[ -n "${MMX_TEST_MEMORY_LOW:-}" ]]; then
 protect_prop+=(-p "MemoryLow=$MMX_TEST_MEMORY_LOW")
fi
if [[ -n "${MMX_TEST_MEMORY_MIN:-}" ]]; then
 protect_prop+=(-p "MemoryMin=$MMX_TEST_MEMORY_MIN")
fi
echo "Safety gate: MemAvailable=${available} KiB; MemoryMax=$limit; swap disabled; MemoryLow=${MMX_TEST_MEMORY_LOW:-none}; MemoryMin=${MMX_TEST_MEMORY_MIN:-none}"
systemd-run --user --wait --pipe --collect --unit="$unit" \
 -p "WorkingDirectory=$PWD" -p "MemoryMax=$limit" -p MemorySwapMax=0 \
 "${protect_prop[@]}" -p Nice=10 -p RuntimeMaxSec=1800 /usr/bin/env "PATH=$PATH" "$@"
