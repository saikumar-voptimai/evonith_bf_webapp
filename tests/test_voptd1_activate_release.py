"""Guarded activation and rollback for the existing VOPTD1 deployment."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.test_jetson_scripts import BASH

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "deploy" / "jetson" / "voptd1"
ACTIVATE = PROFILE / "activate-release.sh"
ROLLBACK = PROFILE / "rollback-release.sh"
pytestmark = pytest.mark.requires_service(BASH is not None, "bash is not installed")
BASH_ENV = {**os.environ, "MSYS": "winsymlinks:sysfiles"}


def _run(*args: str, code: str | None = None, stdin: str = "") -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    command = [BASH]
    if code is not None:
        command += ["-c", code, "bash", ACTIVATE.as_posix(), *args]
    else:
        command += list(args)
    return subprocess.run(
        command, input=stdin, capture_output=True, text=True, timeout=30, check=False, env=BASH_ENV
    )


def _helper(code: str, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return _run(*args, code=f'source "$1"; set +e; shift; {code}', stdin=stdin)


@pytest.mark.parametrize("script", [ACTIVATE, ROLLBACK], ids=lambda path: path.name)
def test_scripts_are_valid_bash_with_lf_endings(script: Path) -> None:
    raw = script.read_bytes()
    assert raw.startswith(b"#!/usr/bin/env bash\n") and b"\r" not in raw
    checked = _run(script.as_posix(), "--help") if script == ACTIVATE else _run("-n", script.as_posix())
    if script == ACTIVATE:
        # --help parses the whole file and intentionally does not require root.
        assert checked.returncode == 0, checked.stderr
    else:
        assert checked.returncode == 0, checked.stderr


def test_versions_and_retention_are_strict() -> None:
    assert _helper('valid_version "$1"', "26.49.01").returncode == 0
    assert _helper('valid_version "$1"', "v26.49.01").returncode != 0
    assert _helper('valid_version "$1"', "26.49.01;id").returncode != 0
    pruned = _helper(
        "printf '%s\\n' 26.50.02 26.50.01 26.49.03 26.49.02 26.49.01 .stage-26.51.01 "
        "| prune_names 3 \"$1\" \"$2\"",
        "26.50.02",
        "26.50.01",
    )
    assert pruned.returncode == 0
    assert pruned.stdout.splitlines() == ["26.49.02", "26.49.01"]


def test_activation_contract_names_both_service_generations_and_identity_checks() -> None:
    text = ACTIVATE.read_text(encoding="utf-8")
    for required in (
        "bf-api.service",
        "bf-worker.service",
        "bf-twin-api.service",
        "bf-twin-worker.service",
        "/api/version",
        "frontend_build",
        "RELEASE.json",
        "rollback_failed_first_activation",
        "prune_releases",
        "flock -n",
    ):
        assert required in text
    assert "KEEP=3" in text
    assert 'rm -rf -- "$WEB_ROOT"' not in text
    assert 'rm -rf -- "$LEGACY_WEB_ROOT"' not in text


FAKE_HOST = r'''
set -euo pipefail
source "$1"
fake=$(mktemp -d)
trap 'rm -rf "$fake"' EXIT
OPT_DIR=$fake/opt
DATA_DIR=$fake/data
WEB_ROOT=$fake/www/evonith
LEGACY_WEB_ROOT=$fake/www/evonith.legacy
LOCK_FILE=$fake/activate.lock
SMOKE_TIMEOUT_S=0
SMOKE_RETRY_S=0
CALLS=$fake/calls
mkdir -p "$OPT_DIR/releases" "$DATA_DIR/storage" "$WEB_ROOT"
printf '<html>legacy</html>\n' >"$WEB_ROOT/200.html"

make_release() {
	local version=$1 dir=$OPT_DIR/releases/$1
	mkdir -p "$dir/.venv/bin" "$dir/src/api" "$dir/frontend/build/_app"
	printf '#!/usr/bin/env bash\n' >"$dir/.venv/bin/python"
	chmod +x "$dir/.venv/bin/python"
	: >"$dir/src/api/main.py"
	printf '<html>%s</html>\n' "$version" >"$dir/frontend/build/200.html"
	printf '{"version":"%s"}\n' "$version" >"$dir/frontend/build/_app/version.json"
	printf 'VERSION=%s\nTAG=v%s\nCOMMIT=%040d\n' "$version" "$version" 1 >"$dir/RELEASE"
	printf '{"tag":"v%s","commit":"%040d","installed_at":"2026-12-05T00:00:00Z"}\n' \
		"$version" 1 >"$dir/RELEASE.json"
	ln -s "$DATA_DIR/storage" "$dir/src/storage"
}

systemctl() {
	printf 'systemctl %s\n' "$*" >>"$CALLS"
	return 0
}

curl() {
	local args="$*" version
	version=$(current_version)
	if [[ ${FAIL_VERSION:-} == "$version" && $args == *'/api/version'* ]]; then return 22; fi
	case $args in
	*'/api/version'*) printf '{"release":"v%s","frontend_build":"%s"}\n' "$version" "$version" ;;
	*'/_app/version.json'*) printf '{"version":"%s"}\n' "$version" ;;
	*'/api/health'*) printf '{"status":"ok"}\n' ;;
	*) printf '<html>ok</html>\n' ;;
	esac
}

sleep() { :; }
'''


def test_first_activation_preserves_legacy_frontend_and_switches_services() -> None:
    code = FAKE_HOST + r'''
make_release 26.49.01
activate_version 26.49.01
printf 'CURRENT=%s\n' "$(current_version)"
printf 'WEB=%s\n' "$(readlink "$WEB_ROOT")"
[[ -d $LEGACY_WEB_ROOT && ! -L $LEGACY_WEB_ROOT ]] && echo LEGACY_SAVED=yes
cat "$CALLS"
'''
    done = _run(code=code)
    assert done.returncode == 0, done.stderr
    assert "CURRENT=26.49.01" in done.stdout
    assert "WEB=" in done.stdout and "/current/frontend/build" in done.stdout
    assert "LEGACY_SAVED=yes" in done.stdout
    assert "systemctl stop bf-worker.service bf-api.service" in done.stdout
    assert "systemctl start bf-twin-api.service" in done.stdout
    assert "systemctl disable bf-api.service bf-worker.service" in done.stdout


def test_failed_first_activation_restores_the_original_deployment() -> None:
    code = FAKE_HOST + r'''
make_release 26.49.01
FAIL_VERSION=26.49.01
set +e
activate_version 26.49.01
status=$?
set -e
printf 'STATUS=%s\n' "$status"
[[ ! -e $OPT_DIR/current && ! -L $OPT_DIR/current ]] && echo CURRENT=absent
[[ -d $WEB_ROOT && ! -L $WEB_ROOT ]] && echo WEB=legacy
[[ ! -e $LEGACY_WEB_ROOT && ! -L $LEGACY_WEB_ROOT ]] && echo BACKUP=restored
cat "$CALLS"
'''
    done = _run(code=code)
    assert done.returncode == 0, done.stderr
    assert "STATUS=3" in done.stdout
    assert "CURRENT=absent" in done.stdout
    assert "WEB=legacy" in done.stdout and "BACKUP=restored" in done.stdout
    assert done.stdout.count("systemctl start bf-api.service") == 1


def test_failed_versioned_activation_rolls_current_back() -> None:
    code = FAKE_HOST + r'''
make_release 26.48.01
make_release 26.49.01
link_atomic releases/26.48.01 "$OPT_DIR/current"
mv "$WEB_ROOT" "$LEGACY_WEB_ROOT"
ln -s "$OPT_DIR/current/frontend/build" "$WEB_ROOT"
FAIL_VERSION=26.49.01
set +e
activate_version 26.49.01
status=$?
set -e
printf 'STATUS=%s CURRENT=%s PREVIOUS=%s\n' "$status" "$(current_version)" "$(previous_version)"
'''
    done = _run(code=code)
    assert done.returncode == 0, done.stderr
    assert "STATUS=3 CURRENT=26.48.01 PREVIOUS=" in done.stdout


def test_legacy_rollback_restores_directory_and_keeps_last_release_as_previous() -> None:
    code = FAKE_HOST + r'''
make_release 26.49.01
activate_version 26.49.01
rollback_to_legacy
[[ ! -e $OPT_DIR/current && ! -L $OPT_DIR/current ]] && echo CURRENT=absent
printf 'PREVIOUS=%s\n' "$(previous_version)"
[[ -d $WEB_ROOT && ! -L $WEB_ROOT ]] && echo WEB=legacy
'''
    done = _run(code=code)
    assert done.returncode == 0, done.stderr
    assert "CURRENT=absent" in done.stdout
    assert "PREVIOUS=26.49.01" in done.stdout
    assert "WEB=legacy" in done.stdout


def test_rollback_wrapper_routes_legacy_and_versioned_requests(tmp_path: Path) -> None:
    fake = tmp_path / "activate"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s|" "$@"\n', encoding="utf-8", newline="\n")
    fake.chmod(0o755)
    env = {**BASH_ENV, "EVONITH_ACTIVATE_BIN": fake.as_posix()}
    assert BASH is not None
    legacy = subprocess.run(
        [BASH, ROLLBACK.as_posix(), "--legacy"], capture_output=True, text=True, check=False, env=env
    )
    version = subprocess.run(
        [BASH, ROLLBACK.as_posix(), "26.49.01"], capture_output=True, text=True, check=False, env=env
    )
    assert legacy.returncode == 0 and legacy.stdout == "--rollback-legacy|"
    assert version.returncode == 0 and version.stdout == "--rollback|26.49.01|"
