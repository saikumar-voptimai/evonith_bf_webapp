#!/usr/bin/env bash
# Stage one CI-built release on the VOPTD1 Jetson without switching `current` or touching services.
set -euo pipefail

APP_USER=${EVONITH_APP_USER:-v-optimaise}
OPT_DIR=${EVONITH_OPT_DIR:-/opt/evonith-bf2}
DATA_DIR=${EVONITH_DATA_DIR:-/var/lib/evonith-bf2}
UV_BIN=${EVONITH_UV_BIN:-/home/v-optimaise/.local/bin/uv}
LOCK_FILE=${EVONITH_LOCK_FILE:-/run/lock/evonith-bf2-stage.lock}
REQUIRED_ARTIFACTS=(source.tar.gz frontend-build.tar.gz uv.lock pnpm-lock.yaml)

usage() {
	printf 'Usage: stage-release.sh VERSION\n'
	printf 'Example: stage-release.sh 26.49.01\n'
}

die() {
	printf 'stage-release.sh: %s\n' "$*" >&2
	exit 1
}

valid_version() { [[ ${1:-} =~ ^[0-9]{2}\.[0-9]{2}\.[0-9]{2}$ ]]; }

manifest_has_exact_files() {
	local expected name
	expected=$(printf '%s\n' "${REQUIRED_ARTIFACTS[@]}" | LC_ALL=C sort)
	awk '
		NF == 2 && length($1) == 64 && $1 !~ /[^[:xdigit:]]/ {
			name = $2
			sub(/^\*/, "", name)
			print name
			next
		}
		{ exit 1 }
	' | LC_ALL=C sort | cmp -s - <(printf '%s\n' "$expected")
}

archive_members_are_below() { # archive prefix
	local archive=$1 prefix=$2 member listing
	listing=$(as_app tar -tzf "$archive") || return 1
	[[ -n $listing ]] || return 1
	while IFS= read -r member; do
		[[ -n $member ]] || return 1
		case $member in
		"$prefix" | "$prefix"/*) ;;
		*) return 1 ;;
		esac
		[[ $member != /* && $member != *'/../'* && $member != ../* ]] || return 1
	done <<<"$listing"
}

archive_contains_regular_files_and_directories_only() {
	as_app tar -tvzf "$1" | awk '
		substr($1, 1, 1) != "-" && substr($1, 1, 1) != "d" { bad = 1 }
		END { exit bad }
	'
}

require_root() { [[ $EUID -eq 0 ]] || die "run as root"; }

app_home() {
	getent passwd "$APP_USER" | awk -F: 'NR == 1 { print $6 }'
}

as_app() {
	local home
	home=$(app_home)
	[[ -n $home ]] || die "cannot determine the home of $APP_USER"
	runuser -u "$APP_USER" -- env \
		HOME="$home" \
		UV_CACHE_DIR="$DATA_DIR/cache/uv" \
		UV_LINK_MODE=copy \
		UV_NO_PROGRESS=1 \
		UV_PYTHON=3.12 \
		UV_PYTHON_DOWNLOADS=never \
		"$@"
}

verify_artifacts() {
	local name version_file
	for name in "${REQUIRED_ARTIFACTS[@]}" SHA256SUMS VERSION; do
		[[ -f $ARTIFACT_DIR/$name && ! -L $ARTIFACT_DIR/$name ]] || die "$ARTIFACT_DIR/$name is missing or not a regular file"
	done
	as_app cat "$ARTIFACT_DIR/SHA256SUMS" | manifest_has_exact_files ||
		die "SHA256SUMS must list exactly: ${REQUIRED_ARTIFACTS[*]}"
	(cd "$ARTIFACT_DIR" && as_app sha256sum --check --strict SHA256SUMS) ||
		die "artifact checksum verification failed"
	version_file=$(as_app sed -n 's/^VERSION=//p' "$ARTIFACT_DIR/VERSION")
	[[ $version_file == "$VERSION" ]] || die "VERSION file names '${version_file:-nothing}', expected $VERSION"
	RELEASE_TAG=$(as_app sed -n 's/^TAG=//p' "$ARTIFACT_DIR/VERSION")
	[[ $RELEASE_TAG == "v$VERSION" ]] || die "VERSION file has no TAG=v$VERSION"
	RELEASE_COMMIT=$(as_app sed -n 's/^COMMIT=//p' "$ARTIFACT_DIR/VERSION")
	[[ $RELEASE_COMMIT =~ ^[0-9a-f]{40}$ ]] || die "VERSION file has no full lowercase Git commit"
	archive_members_are_below "$ARTIFACT_DIR/source.tar.gz" "evonith-bf2-$VERSION" ||
		die "source archive has an unexpected path"
	archive_members_are_below "$ARTIFACT_DIR/frontend-build.tar.gz" build ||
		die "frontend archive has an unexpected path"
	archive_contains_regular_files_and_directories_only "$ARTIFACT_DIR/source.tar.gz" ||
		die "source archive contains a link or special file"
	archive_contains_regular_files_and_directories_only "$ARTIFACT_DIR/frontend-build.tar.gz" ||
		die "frontend archive contains a link or special file"
}

render_release_json() { # tag commit installed-at
	printf '{"tag":"%s","commit":"%s","installed_at":"%s"}\n' "$1" "$2" "$3"
}

prepare_stage() {
	mkdir "$STAGE_DIR"
	chown "$APP_USER:$APP_USER" "$STAGE_DIR"
	chmod 755 "$STAGE_DIR"
	mkdir "$STAGE_DIR/frontend"
	chown "$APP_USER:$APP_USER" "$STAGE_DIR/frontend"
	as_app tar -xzf "$ARTIFACT_DIR/source.tar.gz" -C "$STAGE_DIR" --strip-components=1 \
		--no-same-owner --no-same-permissions
	as_app tar -xzf "$ARTIFACT_DIR/frontend-build.tar.gz" -C "$STAGE_DIR/frontend" \
		--no-same-owner --no-same-permissions
	[[ -f $STAGE_DIR/pyproject.toml && -f $STAGE_DIR/uv.lock && -f $STAGE_DIR/src/api/main.py ]] ||
		die "source archive is not an Evonith BF2 release"
	as_app cmp -s "$STAGE_DIR/uv.lock" "$ARTIFACT_DIR/uv.lock" ||
		die "source uv.lock differs from the built artifact"
	as_app cmp -s "$STAGE_DIR/frontend/pnpm-lock.yaml" "$ARTIFACT_DIR/pnpm-lock.yaml" ||
		die "source pnpm-lock.yaml differs from the built artifact"
	[[ -f $STAGE_DIR/frontend/build/200.html && -f $STAGE_DIR/frontend/build/_app/version.json ]] ||
		die "frontend build is incomplete"
	as_app grep -Eq '"version"[[:space:]]*:[[:space:]]*"'"$VERSION"'"' \
		"$STAGE_DIR/frontend/build/_app/version.json" || die "frontend build does not name version $VERSION"

	# Runtime state is shared by releases and is never taken from a replaceable source directory.
	as_app rm -rf -- "$STAGE_DIR/src/storage"
	as_app ln -s "$DATA_DIR/storage" "$STAGE_DIR/src/storage"
}

sync_python() {
	(
		cd "$STAGE_DIR"
		as_app "$UV_BIN" sync --frozen
		as_app env PYTHONPATH=src:furnace_data ./.venv/bin/python -c \
			'import api.main; import worker.settings; print("PASS: API and worker imports")'
	)
}

finish_stage() {
	local installed_at
	installed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	as_app cp "$ARTIFACT_DIR/VERSION" "$STAGE_DIR/RELEASE"
	render_release_json "$RELEASE_TAG" "$RELEASE_COMMIT" "$installed_at" >"$STAGE_DIR/RELEASE.json"
	chown "$APP_USER:$APP_USER" "$STAGE_DIR/RELEASE.json"
	chmod 644 "$STAGE_DIR/RELEASE.json"
	mv "$STAGE_DIR" "$RELEASE_DIR"
	STAGE_DIR=""
	printf 'STAGED_VERSION=%s\n' "$VERSION"
	printf 'STAGED_PATH=%s\n' "$RELEASE_DIR"
	printf 'No current symlink or service was changed.\n'
}

cleanup() {
	local status=$?
	if [[ -n ${STAGE_DIR:-} && -d $STAGE_DIR ]]; then
		rm -rf -- "$STAGE_DIR"
	fi
	exit "$status"
}

main() {
	[[ $# -eq 1 ]] || { usage >&2; exit 2; }
	VERSION=$1
	valid_version "$VERSION" || die "VERSION must use YY.WW.NN, for example 26.49.01"
	require_root
	id "$APP_USER" >/dev/null 2>&1 || die "runtime user $APP_USER does not exist"
	[[ -x $UV_BIN ]] || die "uv is not executable at $UV_BIN"
	[[ -d $OPT_DIR/releases && -d $OPT_DIR/incoming ]] || die "$OPT_DIR is not prepared"
	[[ -d $DATA_DIR/storage && -d $DATA_DIR/cache/uv ]] || die "$DATA_DIR is not prepared"

	ARTIFACT_DIR=$OPT_DIR/incoming/$VERSION
	RELEASE_DIR=$OPT_DIR/releases/$VERSION
	STAGE_DIR=$OPT_DIR/releases/.stage-$VERSION.$$
	[[ ! -e $RELEASE_DIR ]] || die "$RELEASE_DIR already exists"
	[[ -d $ARTIFACT_DIR && ! -L $ARTIFACT_DIR ]] || die "$ARTIFACT_DIR is missing or is a symlink"

	exec 9>"$LOCK_FILE"
	flock -n 9 || die "another release is being staged"
	trap cleanup EXIT

	printf '== Verify %s\n' "$ARTIFACT_DIR"
	verify_artifacts
	printf '== Unpack %s\n' "$STAGE_DIR"
	prepare_stage
	printf '== Install the ARM64 Python environment\n'
	sync_python
	printf '== Finish\n'
	finish_stage
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
	main "$@"
fi
