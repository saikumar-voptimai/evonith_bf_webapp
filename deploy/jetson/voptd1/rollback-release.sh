#!/usr/bin/env bash
# Roll back VOPTD1 to `previous`, an explicit version, or the preserved original deployment.
set -euo pipefail

ACTIVATE_BIN=${EVONITH_ACTIVATE_BIN:-/usr/local/sbin/evonith-bf2-activate}
if [[ ${1:-} == --legacy ]]; then
	shift
	exec "$ACTIVATE_BIN" --rollback-legacy "$@"
fi
exec "$ACTIVATE_BIN" --rollback "$@"
