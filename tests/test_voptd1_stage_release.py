"""Safety contract for the existing VOPTD1 Jetson staging profile."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.test_jetson_scripts import BASH

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "deploy" / "jetson" / "voptd1"
STAGE = PROFILE / "stage-release.sh"
UNITS = PROFILE / "systemd"
WORKFLOW = ROOT / ".github" / "workflows" / "release-candidate-dry-run.yml"
VERSION_WORKFLOW = ROOT / ".github" / "workflows" / "release-version-dry-run.yml"
pytestmark = pytest.mark.requires_service(BASH is not None, "bash is not installed")


def _bash(code: str, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    command = f'source "$1"; set +e; shift; {code}'
    return subprocess.run(
        [BASH, "-c", command, "bash", STAGE.as_posix(), *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=os.environ,
    )


def test_stage_script_has_valid_bash_and_does_not_activate() -> None:
    raw = STAGE.read_bytes()
    assert raw.startswith(b"#!/usr/bin/env bash\n") and b"\r" not in raw
    assert BASH is not None
    checked = subprocess.run([BASH, "-n", STAGE.as_posix()], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr
    text = raw.decode()
    assert "systemctl" not in text
    assert "ln -s" in text and "STAGE_DIR/src/storage" in text
    assert "OPT_DIR/current" not in text


def test_versions_are_strict_weekly_versions() -> None:
    for version, valid in {
        "26.49.01": True,
        "26.49.99": True,
        "2026.49.01": False,
        "26.9.01": False,
        "v26.49.01": False,
        "26.49.01;id": False,
    }.items():
        assert (_bash('valid_version "$1"', version).returncode == 0) is valid


def test_manifest_must_name_each_expected_file_once() -> None:
    names = ["source.tar.gz", "frontend-build.tar.gz", "uv.lock", "pnpm-lock.yaml"]
    manifest = "".join(f"{'a' * 64}  {name}\n" for name in names)
    assert _bash("manifest_has_exact_files", stdin=manifest).returncode == 0
    assert _bash("manifest_has_exact_files", stdin=manifest + manifest.splitlines()[0] + "\n").returncode != 0
    assert _bash("manifest_has_exact_files", stdin=manifest.replace("uv.lock", "other.lock")).returncode != 0
    assert _bash("manifest_has_exact_files", stdin=manifest + f"{'b' * 64}  ../outside\n").returncode != 0


def test_manifest_hash_check_is_portable_to_jetson_awk() -> None:
    stage = STAGE.read_text(encoding="utf-8")
    assert "length($1) == 64" in stage
    assert "$1 !~ /[^[:xdigit:]]/" in stage
    assert "{64}" not in stage


def test_release_record_matches_the_api_contract() -> None:
    commit = "6aaefe0a7eee4ad95d80dea6c75bb76b509a1929"
    installed_at = "2026-12-05T07:10:12Z"
    rendered = _bash('render_release_json "v26.49.01" "$1" "$2"', commit, installed_at)
    assert rendered.returncode == 0, rendered.stderr
    assert json.loads(rendered.stdout) == {
        "tag": "v26.49.01",
        "commit": commit,
        "installed_at": installed_at,
    }
    assert 'RELEASE_COMMIT =~ ^[0-9a-f]{40}$' in STAGE.read_text(encoding="utf-8")


def test_profile_units_match_the_existing_server_contract() -> None:
    api = (UNITS / "bf-twin-api.service").read_text(encoding="utf-8")
    worker = (UNITS / "bf-twin-worker.service").read_text(encoding="utf-8")
    for unit in (api, worker):
        assert "User=v-optimaise" in unit
        assert "Group=v-optimaise" in unit
        assert "WorkingDirectory=/opt/evonith-bf2/current" in unit
        assert "EnvironmentFile=/etc/evonith-bf2/env" in unit
        assert "WantedBy=multi-user.target" in unit
        assert "/opt/bf-webapp" not in unit and "bfapp" not in unit
    assert "--workers 1" in api
    assert "-m arq worker.settings.WorkerSettings" in worker


def test_jetson_release_is_intentional_retry_safe_and_can_activate() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "deploy_on_jetson:" in workflow
    assert "- release" in workflow
    assert "\n    paths:" not in workflow
    assert "- jetson-staging" not in workflow
    assert "- feature/jetson-connectivity" not in workflow
    assert "github.event_name == 'push' || inputs.deploy_on_jetson" in workflow
    assert "actions/upload-artifact@" not in workflow
    assert "actions/download-artifact@" not in workflow
    assert "GitHub artifact stored: no" in workflow
    assert "sudo -n /usr/local/sbin/evonith-bf2-stage '$VERSION'" in workflow
    assert "steps.remote_release.outputs.staged != 'true'" in workflow
    assert "grep -Fxq 'COMMIT=$GITHUB_SHA'" in workflow
    assert "sudo -n /usr/local/sbin/evonith-bf2-activate '$VERSION'" in workflow
    assert 'if existing="$(' in workflow
    assert "--jq '.object.type + \" \" + .object.sha' 2>/dev/null || true" not in workflow
    assert '"repos/$GITHUB_REPOSITORY/git/refs"' in workflow
    assert "Production activated: yes" in workflow


def test_version_dry_run_has_no_automatic_push_trigger() -> None:
    workflow = VERSION_WORKFLOW.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "\n  push:" not in workflow
