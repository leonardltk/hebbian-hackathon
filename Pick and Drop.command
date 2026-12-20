#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then
    exec ./stationary --cloud --start
fi
exec ./app start "$@"
