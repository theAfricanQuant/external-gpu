#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
CFG_DIR="$HOME/.config/external-gpu"

mkdir -p "$BIN_DIR" "$CFG_DIR"

chmod +x "$REPO_DIR/external-gpu" "$REPO_DIR/colab-gpu" "$REPO_DIR/kaggle-gpu" "$REPO_DIR/remote_serve.py" "$REPO_DIR/kaggle_serve.py"

ln -sf "$REPO_DIR/external-gpu" "$BIN_DIR/external-gpu"
ln -sf "$REPO_DIR/colab-gpu"    "$BIN_DIR/colab-gpu"
ln -sf "$REPO_DIR/kaggle-gpu"   "$BIN_DIR/kaggle-gpu"
ln -sf "$REPO_DIR/remote_serve.py" "$CFG_DIR/remote_serve.py"
ln -sf "$REPO_DIR/kaggle_serve.py" "$CFG_DIR/kaggle_serve.py"

if [[ ! -f "$CFG_DIR/config.env" ]]; then
  cp "$REPO_DIR/config.env.example" "$CFG_DIR/config.env"
  echo "Created $CFG_DIR/config.env"
else
  echo "Kept existing $CFG_DIR/config.env"
fi

echo "Installed:"
echo "  $BIN_DIR/external-gpu -> $REPO_DIR/external-gpu"
echo "  $BIN_DIR/colab-gpu    -> $REPO_DIR/colab-gpu"
echo "  $BIN_DIR/kaggle-gpu   -> $REPO_DIR/kaggle-gpu"
echo "  $BIN_DIR/external-gpu      -> $REPO_DIR/external-gpu (alias)"
echo "  $CFG_DIR/remote_serve.py -> $REPO_DIR/remote_serve.py"
echo "Run 'external-gpu help' or 'colab-gpu help' to verify."
