#!/bin/sh
# One foreground controller. Starts locked and never enables motors.
set -eu
cd "$(dirname "$0")"
exec ./jog --live --codex
