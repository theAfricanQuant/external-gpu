# gpu-llm

Standalone CLI for running OpenAI-compatible GGUF models on Google Colab GPUs (paid `L4` / `A100` or free `T4` fallback) over a **private SSH port-forward** — no LM Studio, no Bionic, no LM Link, and no public tunnels.

> **Status:** End-to-end verified on **Colab T4** (`llama-server` prebuilt CUDA binary, single-file GGUF download, private `colab ssh` tunnel, `/health`, idempotent `ensure`, `/v1/models`, `/v1/chat/completions`, and clean `stop`). `colab-l4` uses the exact same flow; L4 was temporarily HTTP 503 during testing.

## Why

- **Agent-friendly overnight lifecycle:** Any agent (`agy`, `pi`, OpenCode, Hermes, scripts) can call `gpu-llm ensure auto` to start/reuse compute, `gpu-llm status --json` to inspect state, and `gpu-llm stop` to shut down when finished so compute units aren't wasted.
- **Automatic paid → free downgrade:** Uses `colab-l4` (35B Qwen4 GGUF) when your Colab balance is above `MIN_BALANCE_PAID`, and falls back to `colab-t4` (7B Qwen2.5-Coder GGUF) if balance is low or L4 returns HTTP 503 under `auto`.
- **Private transport:** Uses `colab ssh --proxy-mode` + OpenSSH `-L 127.0.0.1:1236:127.0.0.1:8080`. No desktop app, no pairing codes, no public URL.
- **Idle watchdog with hard-timeout keep-alive:** Polls `llama-server`'s `/slots` endpoint so active generation resets the idle timer, restarts dropped SSH tunnels, sends a `timeout 25`-bounded Colab kernel ping so Colab doesn't reclaim an active VM, and shuts down after `IDLE_STOP_MIN` minutes idle.

## Requirements

- Linux/macOS with `bash`, `ssh`, `curl`, `jq`, and an SSH public key (`~/.ssh/id_ed25519.pub`)
- Authenticated `colab` CLI (`colab usage` works)
- Optional (for future `kaggle-t4` support): `kaggle` CLI + `~/.kaggle/kaggle.json` + `KAGGLE_KERNEL_SLUG`

## Install

### Linux

```bash
git clone https://github.com/theAfricanQuant/gpu-llm.git
cd gpu-llm
./install.sh
```

### macOS

```bash
brew install jq
git clone https://github.com/theAfricanQuant/gpu-llm.git
cd gpu-llm
./install.sh
```

*(Everything heavy runs on the Linux Colab VM. `setsid` and `timeout` are already guarded in `gpu-llm`.)*

### Windows

- **WSL2 (recommended):** Install Ubuntu via `wsl --install`, install `jq`, `curl`, `openssh-client`, and the `colab` CLI inside WSL, generate an SSH key (`ssh-keygen -t ed25519`), then run the Linux install steps above. Windows apps can reach `http://127.0.0.1:1236/v1` directly through WSL2 localhost forwarding.
- **Git Bash (workaround, untested):** Install `jq` (`winget install jqlang.jq`), ensure `colab` and `ssh` are on your `PATH`, and run `gpu-llm` from Git Bash. `setsid` is absent so background detachment/cleanup behaves less reliably than WSL2.
- **Native PowerShell/CMD:** Not supported directly (the CLI is Bash-based). Use WSL2 or Git Bash.

## Usage

```bash
# List profiles and built-in model keys
gpu-llm profiles
gpu-llm models

# Start default paid L4 (or `auto` to walk FALLBACK_CHAIN on low balance / HTTP 503)
gpu-llm start colab-l4
gpu-llm start colab-l4 --model inkling-2-mini
gpu-llm start colab-l4 --wait   # keep retrying every 30s until L4 allocates (never downgrades)
gpu-llm ensure auto

# Check status (human or JSON for agents)
gpu-llm status
gpu-llm status --json

# Export OpenAI-compatible env vars
eval "$(gpu-llm env)"   # http://127.0.0.1:1236/v1, API key: local

# Clean shutdown (tunnel + watchdog + gpu-llm's Colab session only)
gpu-llm stop
```

## Profiles

| Profile | GPU | Default Model | Context |
|---|---|---|---|
| `colab-l4` (default) | Colab L4 (24 GB paid) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-Q3_K_XL`) | `98304` (`q8_0` KV) |
| `colab-a100` | Colab A100 (40/80 GB) | Same as `colab-l4` | `98304` (`q8_0` KV) |
| `colab-t4` | Colab T4 (15 GB free) | `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M`) | `32768` |
| `kaggle-t4` | Kaggle T4 (free) | Same as `colab-t4` *(requires `kaggle` CLI + kernel slug)* | `32768` |
| `auto` | L4 if balance ≥ `5.0` | Falls back to `colab-t4` on low balance or L4 HTTP 503 | — |

Customize models, ports, thresholds, or idle timeout in `~/.config/gpu-llm/config.env` (copied from `config.env.example`).

## Kaggle note

`kaggle-t4` checks for the `kaggle` CLI, `~/.kaggle/kaggle.json`, and `KAGGLE_KERNEL_SLUG` and reports kernel status. Kaggle does not provide a built-in SSH proxy like `colab ssh`, so remote serving there requires a notebook kernel plus your preferred private tunnel.
