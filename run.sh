#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -d "/Applications/MY AI.app" ]; then
    "$DIR/build_app.sh"
fi

echo "Launching /Applications/MY AI.app..."
open "/Applications/MY AI.app"
