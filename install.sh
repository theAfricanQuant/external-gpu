#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
CFG_DIR="$HOME/.config/gpu-llm"

mkdir -p "$BIN_DIR" "$CFG_DIR"

ln -sf "$REPO_DIR/gpu-llm" "$BIN_DIR/gpu-llm"
ln -sf "$REPO_DIR/remote_serve.py" "$CFG_DIR/remote_serve.py"
chmod +x "$REPO_DIR/gpu-llm" "$REPO_DIR/remote_serve.py"

if [[ ! -f "$CFG_DIR/config.env" ]]; then
  cp "$REPO_DIR/config.env.example" "$CFG_DIR/config.env"
  echo "Created $CFG_DIR/config.env"
else
  echo "Kept existing $CFG_DIR/config.env"
fi

echo "Installed:"
echo "  $BIN_DIR/gpu-llm -> $REPO_DIR/gpu-llm"
echo "  $CFG_DIR/remote_serve.py -> $REPO_DIR/remote_serve.py"
echo "Run 'gpu-llm help' to verify."
