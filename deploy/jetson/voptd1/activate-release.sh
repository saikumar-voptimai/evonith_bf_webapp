#!/usr/bin/env bash
# Activate one already-staged VOPTD1 release. The first activation preserves the legacy frontend and services;
# later activations switch the versioned `current` symlink. Every failed switch attempts an automatic rollback.
set -euo pipefail

APP_USER=v-optimaise
OPT_DIR=/opt/evonith-bf2
DATA_DIR=/var/lib/evonith-bf2
WEB_ROOT=/var/www/evonith
LEGACY_WEB_ROOT=/var/www/evonith.legacy
LOCK_FILE=/run/lock/evonith-bf2-activate.lock
KEEP=3
SMOKE_TIMEOUT_S=90
SMOKE_RETRY_S=2
SITE_HOST=evonith-bf2.v-optimai.com
SITE_ADDRESS=192.168.1.113

NEW_API=bf-twin-api.service
NEW_WORKER=bf-twin-worker.service
LEGACY_API=bf-api.service
LEGACY_WORKER=bf-worker.service

usage() {
	cat <<'EOF'
Usage: activate-release.sh VERSION
       activate-release.sh --rollback [VERSION]
       activate-release.sh --rollback-legacy

VERSION uses YY.WW.NN, for example 26.49.01. Rollback without VERSION selects `previous`.
EOF
}

note() { printf '== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'activate-release.sh: %s\n' "$*" >&2; exit 1; }
valid_version() { [[ ${1:-} =~ ^[0-9]{2}\.[0-9]{2}\.[0-9]{2}$ ]]; }
require_root() { [[ $EUID -eq 0 ]] || die "run as root (sudo)"; }
release_dir() { printf '%s/releases/%s\n' "$OPT_DIR" "$1"; }

link_version() { # current|previous: print a safe version or nothing when absent
	local link=$OPT_DIR/$1 target version
	[[ -L $link ]] || return 0
	target=$(readlink "$link")
	version=${target##*/}
	valid_version "$version" || die "$link has unsafe target $target"
	[[ $target == "releases/$version" || $target == "$OPT_DIR/releases/$version" ]] ||
		die "$link points outside releases: $target"
	printf '%s\n' "$version"
}

current_version() { link_version current; }
previous_version() { link_version previous; }

link_atomic() { # target link
	local target=$1 link=$2 tmp=$2.new.$$
	rm -f -- "$tmp"
	ln -s "$target" "$tmp"
	mv -Tf -- "$tmp" "$link"
}

set_release_links() { # new-current [new-previous]
	local current=$1 previous=${2:-}
	if [[ -n $previous ]]; then
		link_atomic "releases/$previous" "$OPT_DIR/previous"
	else
		rm -f -- "$OPT_DIR/previous"
	fi
	link_atomic "releases/$current" "$OPT_DIR/current"
}

release_is_ready() { # version
	local version=$1 dir
	dir=$(release_dir "$version")
	[[ -d $dir && ! -L $dir ]] || { warn "$dir is missing or is a symlink"; return 1; }
	[[ -x $dir/.venv/bin/python && -f $dir/src/api/main.py ]] ||
		{ warn "$dir has no runnable API environment"; return 1; }
	[[ -f $dir/frontend/build/200.html && -f $dir/frontend/build/_app/version.json ]] ||
		{ warn "$dir has no complete frontend build"; return 1; }
	[[ -f $dir/RELEASE && -f $dir/RELEASE.json ]] || { warn "$dir has no release identity"; return 1; }
	grep -Fxq "VERSION=$version" "$dir/RELEASE" || { warn "$dir/RELEASE names another version"; return 1; }
	grep -Eq '"tag"[[:space:]]*:[[:space:]]*"v'"$version"'"' "$dir/RELEASE.json" ||
		{ warn "$dir/RELEASE.json names another tag"; return 1; }
	grep -Eq '"commit"[[:space:]]*:[[:space:]]*"[0-9a-f]{40}"' "$dir/RELEASE.json" ||
		{ warn "$dir/RELEASE.json has no full Git commit"; return 1; }
	grep -Eq '"version"[[:space:]]*:[[:space:]]*"'"$version"'"' "$dir/frontend/build/_app/version.json" ||
		{ warn "$dir frontend names another version"; return 1; }
	[[ -L $dir/src/storage && $(readlink -f "$dir/src/storage") == "$DATA_DIR/storage" ]] ||
		{ warn "$dir/src/storage is not the persistent storage link"; return 1; }
}

web_root_is_versioned() {
	[[ -L $WEB_ROOT && $(readlink "$WEB_ROOT") == "$OPT_DIR/current/frontend/build" ]]
}

install_versioned_web_root() {
	local tmp=$WEB_ROOT.new.$$
	[[ -d $WEB_ROOT && ! -L $WEB_ROOT ]] || { warn "$WEB_ROOT is not the legacy frontend directory"; return 1; }
	[[ ! -e $LEGACY_WEB_ROOT && ! -L $LEGACY_WEB_ROOT ]] ||
		{ warn "$LEGACY_WEB_ROOT already exists"; return 1; }
	mv -- "$WEB_ROOT" "$LEGACY_WEB_ROOT" || return 1
	if ! ln -s "$OPT_DIR/current/frontend/build" "$tmp" || ! mv -Tf -- "$tmp" "$WEB_ROOT"; then
		rm -f -- "$tmp" "$WEB_ROOT"
		mv -- "$LEGACY_WEB_ROOT" "$WEB_ROOT" || true
		return 1
	fi
}

restore_legacy_web_root() {
	if [[ -L $WEB_ROOT ]]; then
		web_root_is_versioned || { warn "$WEB_ROOT has an unexpected symlink target"; return 1; }
		rm -f -- "$WEB_ROOT"
	elif [[ -e $WEB_ROOT ]]; then
		warn "$WEB_ROOT exists and is not the managed symlink"
		return 1
	fi
	[[ -d $LEGACY_WEB_ROOT && ! -L $LEGACY_WEB_ROOT ]] ||
		{ warn "$LEGACY_WEB_ROOT is not the saved frontend"; return 1; }
	mv -- "$LEGACY_WEB_ROOT" "$WEB_ROOT"
}

stop_new() { systemctl stop "$NEW_WORKER" "$NEW_API"; }
start_new() { systemctl start "$NEW_API" && systemctl start "$NEW_WORKER"; }
stop_legacy() { systemctl stop "$LEGACY_WORKER" "$LEGACY_API"; }
start_legacy() { systemctl start "$LEGACY_API" && systemctl start "$LEGACY_WORKER"; }
enable_new() { systemctl enable "$NEW_API" "$NEW_WORKER" && systemctl disable "$LEGACY_API" "$LEGACY_WORKER"; }
enable_legacy() { systemctl enable "$LEGACY_API" "$LEGACY_WORKER" && systemctl disable "$NEW_API" "$NEW_WORKER"; }

body_has() { grep -Fq "$2" <<<"$1"; }

new_release_is_healthy() { # version
	local version=$1 local_version caddy_version
	systemctl is-active --quiet "$NEW_API" || return 1
	systemctl is-active --quiet "$NEW_WORKER" || return 1
	local_version=$(curl -fsS --max-time 5 http://127.0.0.1:8100/api/version 2>/dev/null) || return 1
	body_has "$local_version" '"release":"v'"$version"'"' || return 1
	body_has "$local_version" '"frontend_build":"'"$version"'"' || return 1
	caddy_version=$(curl -fsS --max-time 5 --resolve "$SITE_HOST:443:$SITE_ADDRESS" \
		"https://$SITE_HOST/api/version" 2>/dev/null) || return 1
	body_has "$caddy_version" '"release":"v'"$version"'"' || return 1
	body_has "$caddy_version" '"frontend_build":"'"$version"'"' || return 1
	curl -fsS --max-time 5 --resolve "$SITE_HOST:443:$SITE_ADDRESS" \
		"https://$SITE_HOST/_app/version.json" 2>/dev/null | grep -Fq '"version":"'"$version"'"'
}

legacy_is_healthy() {
	local body
	systemctl is-active --quiet "$LEGACY_API" || return 1
	systemctl is-active --quiet "$LEGACY_WORKER" || return 1
	body=$(curl -fsS --max-time 5 http://127.0.0.1:8100/api/health 2>/dev/null) || return 1
	body_has "$body" '"status":"ok"' || return 1
	curl -fsS --max-time 5 --resolve "$SITE_HOST:443:$SITE_ADDRESS" "https://$SITE_HOST/" 2>/dev/null |
		grep -Fqi '<html'
}

wait_for() { # label check-function [args]
	local label=$1 check=$2 deadline=$((SECONDS + SMOKE_TIMEOUT_S))
	shift 2
	until "$check" "$@"; do
		if ((SECONDS >= deadline)); then
			warn "$label did not become healthy within $SMOKE_TIMEOUT_S seconds"
			return 1
		fi
		sleep "$SMOKE_RETRY_S"
	done
	note "$label is healthy"
}

prune_names() { # keep current previous; version names on stdin, newest first
	local keep=$1 current=$2 previous=$3 count=0 name
	while IFS= read -r name; do
		valid_version "$name" || continue
		count=$((count + 1))
		if ((count > keep)) && [[ $name != "$current" && $name != "$previous" ]]; then
			printf '%s\n' "$name"
		fi
	done
}

prune_releases() {
	local current previous name removed=0 names=()
	current=$(current_version)
	previous=$(previous_version)
	while IFS= read -r name; do names+=("$name"); done < <(
		for name in "$OPT_DIR"/releases/*; do
			[[ -d $name && ! -L $name ]] || continue
			name=${name##*/}
			valid_version "$name" && printf '%s\n' "$name"
		done | sort -Vr
	)
	while IFS= read -r name; do
		[[ -n $name ]] || continue
		rm -rf -- "$(release_dir "$name")"
		note "removed releases/$name"
		removed=$((removed + 1))
	done < <(printf '%s\n' "${names[@]}" | prune_names "$KEEP" "$current" "$previous")
	((removed)) || note "retention: no release to remove"
}

log_result() { # action version result
	printf '%s action=%s version=%s result=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$3" \
		>>"$OPT_DIR/release.log"
}

rollback_failed_first_activation() { # reason
	local reason=$1
	warn "$reason; restoring the legacy deployment"
	stop_new || true
	restore_legacy_web_root || return 1
	rm -f -- "$OPT_DIR/current" "$OPT_DIR/previous"
	start_legacy || return 1
	enable_legacy || return 1
	wait_for "legacy deployment" legacy_is_healthy
}

activate_first_release() { # version
	local version=$1 failure
	note "first cutover: legacy deployment -> $version"
	trap '' INT TERM HUP
	if ! stop_legacy; then
		start_legacy && wait_for "legacy deployment" legacy_is_healthy ||
			die "could not stop the legacy services and could not confirm their recovery"
		die "could not stop the legacy services; the legacy deployment serves again"
	fi
	if ! set_release_links "$version"; then
		rm -f -- "$OPT_DIR/current" "$OPT_DIR/previous"
		start_legacy && wait_for "legacy deployment" legacy_is_healthy ||
			die "could not create current and could not recover the legacy services"
		die "could not create the current release link; the legacy deployment serves again"
	fi
	if ! install_versioned_web_root; then
		rm -f -- "$OPT_DIR/current" "$OPT_DIR/previous"
		start_legacy && wait_for "legacy deployment" legacy_is_healthy ||
			die "could not switch the frontend and could not recover the legacy services"
		die "could not preserve and switch the frontend root; the legacy deployment serves again"
	fi
	if start_new && wait_for "release $version" new_release_is_healthy "$version" && enable_new; then
		prune_releases
		log_result activate "$version" installed
		note "activated $version; legacy frontend retained at $LEGACY_WEB_ROOT"
		return 0
	fi
	failure="release $version failed its service or smoke check"
	if rollback_failed_first_activation "$failure"; then
		log_result activate "$version" rolled-back-to-legacy
		warn "$failure; the legacy deployment serves again"
		return 3
	fi
	log_result activate "$version" rollback-failed
	die "$failure and the legacy rollback failed"
}

activate_versioned_release() { # new old old-previous
	local new=$1 old=$2 old_previous=$3 failure
	note "versioned cutover: $old -> $new"
	web_root_is_versioned || die "$WEB_ROOT is not the managed current-release symlink"
	trap '' INT TERM HUP
	if ! stop_new; then
		start_new && wait_for "release $old" new_release_is_healthy "$old" ||
			die "could not stop the versioned services and could not confirm $old recovered"
		die "could not stop the versioned services; $old serves again"
	fi
	if ! set_release_links "$new" "$old"; then
		set_release_links "$old" "$old_previous" || die "could not switch current and could not restore its links"
		start_new && wait_for "release $old" new_release_is_healthy "$old" ||
			die "could not switch current and could not recover $old"
		die "could not switch current to $new; $old serves again"
	fi
	if start_new && wait_for "release $new" new_release_is_healthy "$new" && enable_new; then
		prune_releases
		log_result activate "$new" installed
		note "activated $new; previous is $old"
		return 0
	fi
	failure="release $new failed its service or smoke check"
	warn "$failure; rolling back to $old"
	stop_new || true
	set_release_links "$old" "$old_previous" || die "$failure and links could not be restored"
	if start_new && wait_for "rollback release $old" new_release_is_healthy "$old" && enable_new; then
		log_result activate "$new" "rolled-back-to-$old"
		warn "$failure; $old serves again"
		return 3
	fi
	log_result activate "$new" rollback-failed
	die "$failure and rollback to $old failed"
}

activate_version() { # version
	local version=$1 old old_previous
	valid_version "$version" || die "VERSION must use YY.WW.NN, for example 26.49.01"
	release_is_ready "$version" || die "release $version is not ready"
	old=$(current_version)
	old_previous=$(previous_version)
	[[ $old != "$version" ]] || { note "$version is already current"; return 0; }
	if [[ -n $old ]]; then
		activate_versioned_release "$version" "$old" "$old_previous"
	else
		[[ -d $WEB_ROOT && ! -L $WEB_ROOT ]] || die "$WEB_ROOT is not the legacy frontend directory"
		activate_first_release "$version"
	fi
}

rollback_to_legacy() {
	local old
	old=$(current_version)
	[[ -n $old ]] || die "no versioned release is active"
	web_root_is_versioned || die "$WEB_ROOT is not the managed current-release symlink"
	[[ -d $LEGACY_WEB_ROOT && ! -L $LEGACY_WEB_ROOT ]] || die "$LEGACY_WEB_ROOT is unavailable"
	note "rollback: $old -> legacy deployment"
	trap '' INT TERM HUP
	stop_new || die "could not stop the versioned services"
	restore_legacy_web_root || die "could not restore the legacy frontend"
	if start_legacy && wait_for "legacy deployment" legacy_is_healthy && enable_legacy; then
		link_atomic "releases/$old" "$OPT_DIR/previous"
		rm -f -- "$OPT_DIR/current"
		log_result rollback "$old" legacy
		note "legacy deployment restored; last versioned release is $old"
		return 0
	fi
	warn "legacy rollback failed; restoring $old"
	stop_legacy || true
	install_versioned_web_root || die "legacy rollback failed and versioned frontend could not be restored"
	if start_new && wait_for "release $old" new_release_is_healthy "$old" && enable_new; then
		log_result rollback "$old" legacy-failed-version-restored
		warn "legacy rollback failed; $old serves again"
		return 3
	fi
	log_result rollback "$old" rollback-failed
	die "legacy rollback failed and $old could not be restored"
}

acquire_lock() {
	mkdir -p "$(dirname "$LOCK_FILE")"
	exec 9>"$LOCK_FILE"
	flock -n 9 || die "another activation or rollback is running"
}

main() {
	local mode=activate version=""
	case ${1:-} in
	--rollback)
		mode=rollback
		shift
		version=${1:-}
		(($# <= 1)) || { usage >&2; exit 2; }
		;;
	--rollback-legacy)
		mode=legacy
		shift
		(($# == 0)) || { usage >&2; exit 2; }
		;;
	-h | --help)
		usage
		exit 0
		;;
	-*) usage >&2; exit 2 ;;
	*)
		version=${1:-}
		(($# == 1)) || { usage >&2; exit 2; }
		;;
	esac
	require_root
	[[ -d $OPT_DIR/releases && -d $DATA_DIR/storage ]] || die "deployment directories are not prepared"
	acquire_lock
	case $mode in
	activate) activate_version "$version" ;;
	rollback)
		[[ -n $version ]] || version=$(previous_version)
		[[ -n $version ]] || die "no previous release; use rollback-release.sh --legacy for the original deployment"
		activate_version "$version"
		;;
	legacy) rollback_to_legacy ;;
	esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
	main "$@"
fi
