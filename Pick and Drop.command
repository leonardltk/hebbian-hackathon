#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
umask 077
exec .venv/bin/python -B -u -m throw_lab.placement.operator_run "$@"
