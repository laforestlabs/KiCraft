#!/usr/bin/env bash
# Run a foreground load generator on this machine while its lease lives on the
# serving host. A signal/disconnect is not proof that all traffic drained.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo 'Usage: bash scripts/run-remote-loadtest.sh SSH_HOST COMMAND [ARG ...]' >&2
    exit 2
fi
host="$1"
shift
command='cd ~/KiCraft && .venv/bin/python -B -m kicraft.server.deployment_idle'
lease="$(ssh -- "$host" "$command begin-loadtest")"
if [[ ! "$lease" =~ ^[0-9a-f]{32}$ ]]; then
    echo 'Serving host did not return an off-host load-test lease ID' >&2
    exit 1
fi
trap 'echo "Interrupted; serving lease $lease remains active until traffic stops" >&2; exit 130' INT
trap 'echo "Interrupted; serving lease $lease remains active until traffic stops" >&2; exit 143' TERM HUP
export KICRAFT_REMOTE_LOADTEST_LEASE="$lease"
rc=0
"$@" || rc=$?
if (( rc >= 128 )); then
    echo "Load generator was interrupted; serving lease $lease remains active" >&2
    exit "$rc"
fi
if ! ssh -- "$host" "$command finish-loadtest $lease"; then
    echo "Could not clear serving lease $lease; verify traffic stopped before clearing it" >&2
    exit 1
fi
exit "$rc"
