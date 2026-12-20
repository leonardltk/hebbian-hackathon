#!/bin/sh
set -eu

usage() {
    cat <<'EOF'
Pick and Drop  |  Supervised physical arm

  ./app preflight            Read RUA Cloud arm and cameras without control.
  ./app start                Check home, then review the workspace.
  ./app start --supervised   Confirm bench checks. Powered reset still prompts.
  ./app start --check        Check local files and dependencies offline.

With --supervised you confirm exclusive control, empty jaws, clear paths
and support at power-off, including an upright return. Stay at the stop.

Use --driver astra-grasp for one grasp review per attempt (default).
Use --driver astra for reviews throughout the cycle.

Cycles can repeat automatically.
Ctrl-C exits the app. An accepted RUA job can continue.
EOF
}

case ${1-} in
    ''|-h|--help) usage; exit 0 ;;
    preflight) [ "$#" -eq 1 ] || { usage >&2; exit 2; }; set -- --preflight ;;
    start) shift ;;
    *) echo "Unknown command '$1'." >&2; usage >&2; exit 2 ;;
esac

case ${1-} in
    -h|--help) usage; exit 0 ;;
    --check) [ "$#" -eq 1 ] || { usage >&2; exit 2; } ;;
esac

cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
umask 077

if [ ! -x .venv/bin/python ]; then
    echo 'Python environment missing. Run uv sync --locked --group sim here.' >&2
    exit 1
fi
if [ ! -f .local/placement-bench.json ] || [ ! -r .local/placement-bench.json ]; then
    echo 'Cannot read .local/placement-bench.json. Use the configured bench checkout.' >&2
    exit 1
fi
if ! command -v rua >/dev/null; then
    echo 'Install the RUA CLI on the bench Mac.' >&2
    exit 1
fi

if [ "${1-}" = --check ]; then
    .venv/bin/python -B -c 'import throw_lab.placement.operator_run'
    echo 'Found the bench configuration, Python dependencies and RUA CLI.'
    echo 'No connection made. Login, cameras and arm state remain unchecked.'
    exit 0
fi

exec .venv/bin/python -B -u -m throw_lab.placement.operator_run "$@"
