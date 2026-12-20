#!/bin/sh
# Double-click to use the already running app or start one local server.
set -eu
cd "$(dirname "$0")"
export PATH="$PATH:/opt/homebrew/bin:$HOME/.local/bin:/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS"
url="http://127.0.0.1:8741/"
throw_again_ready() {
  curl --noproxy '*' --silent --fail --max-time 2 "$url" | grep -q '<title>Throw Again · Silver Lane</title>'
}
if throw_again_ready; then
  open "$url"
  exit 0
fi
echo "Opening Throw Again. Keep this terminal open during use."
echo "Before closing, verify the arm is supported and disabled in RUA."
(
  attempt=0
  while [ "$attempt" -lt 60 ]; do
    attempt=$((attempt + 1))
    if throw_again_ready; then
      open "$url"
      exit 0
    fi
    sleep 1
  done
) &
exec ./throw --silver-lane --codex
