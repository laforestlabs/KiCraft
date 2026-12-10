#!/usr/bin/env bash
# Canonical production deployment: restart both services, then verify health.
#
# The live 34-brief design canary (deploy/verify-design-canary.sh) is
# deliberately NOT part of this path: while the pipeline is being stabilised a
# deploy must not be blocked by a provider/budget failure. Run it manually when
# you want the end-to-end real-provider gate:
#     ./deploy/verify-design-canary.sh
#     ./deploy/verify-design-canary.sh rp2040-min   # diagnostic subset
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --require-idle && $# == 1 ]]; then
    exec .venv/bin/python -B -m kicraft.server.deployment_idle restart
fi
if (( $# != 0 )); then
    echo "Usage: $0 [--require-idle]" >&2
    exit 2
fi

manager="$(.venv/bin/python -B -m kicraft.server.service_control mode)"
if [[ "$manager" == user ]]; then
    if [[ -z "${KICRAFT_DEPLOY_ADMISSION_FD:-}" ]]; then
        exec .venv/bin/python -B -m kicraft.server.deployment_idle restart
    fi
    exec .venv/bin/python -B -m kicraft.server.service_control restart
fi

./deploy/restart-web.sh
./deploy/restart-build-worker.sh

echo "production health passed: web and newly started build worker are ready"
