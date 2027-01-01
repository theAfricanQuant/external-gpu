# external-gpu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/theAfricanQuant/external-gpu/blob/main/colab_serve.ipynb)

Run OpenAI-compatible GGUF models on external GPUs — **Google Colab** (`L4` / `A100` / `T4`) and **Kaggle** (free dual `T4×2`, `30 GB` total VRAM) — directly via `llama-server`.

**Direct Colab notebook:** `https://colab.research.google.com/github/theAfricanQuant/external-gpu/blob/main/colab_serve.ipynb`

## Set up with an AI assistant

Hand this repo or README to any LLM (ChatGPT, Claude, Gemini, Cursor, Pi, OpenCode, etc.) and paste the prompt below to have it walk you through setup or configure your machine:

```text
Help me set up external-gpu using this repository's README.

1. Guide me through choosing the right workflow: Colab Browser Notebook (recommended, with a permanent free ngrok static domain), Colab CLI SSH, or Kaggle T4x2.
2. If using the Colab notebook, walk me step-by-step through adding the required secrets (`NGROK_AUTHTOKEN`, `NGROK_DOMAIN`, `EGPU_API_KEY`, and optional `HF_TOKEN`) in Colab Secrets and enabling Notebook access — never ask me to paste real tokens, keys, or domains into chat.
3. If using Kaggle T4x2, guide me through installing the Kaggle CLI, enabling phone verification in Kaggle account settings, authenticating with `kaggle auth login` (and renaming any old `~/.kaggle/kaggle.json` that shadows OAuth), starting with `kaggle-gpu start --free` (optionally `--model qwen2.5-coder-32b` or `--model qwen4`), and manually cancelling a running kernel in the Kaggle UI if needed.
4. Help me configure my client (`~/.pi/agent/models.json` for Pi and/or `~/.config/opencode/opencode.json` for OpenCode) and verify that `<base-url>/v1/models` returns `HTTP 200`.
5. If I hit `ERR_NGROK_3200`, Colab secret toggle resets, orphaned Colab sessions (`colab sessions`), or HTTP 503 capacity errors, follow the troubleshooting steps in this README to diagnose and fix them.
```

## Three workflows

### 1. Colab Browser Notebook (`colab_serve.ipynb`) — recommended

Click **Open In Colab** above, pick **Runtime → Change runtime type → L4 GPU** (or A100 / T4), and run cells **1 → 5** in order.

- Runs `llama-server` (CUDA 12.8) directly on Colab behind an auth-protected tunnel.
- Prints a **READY** banner with `Base URL`, `Model`, `API key`, and `Context`.
- Sync the banner into local Pi and OpenCode configs in one step:
  ```bash
  external-gpu sync-banner <<'END'
  Base URL : https://<your-domain>.ngrok-free.dev/v1
  Model    : qwen4-35b-a3b-uncensored-heretic-v3
  API key  : egpu-<your-fixed-key>
  Context  : 98304 (q8_0 KV, --jinja)
  END
  ```
- Auto-stops and releases the runtime after `IDLE_STOP_MIN` minutes idle (default `20m`), or use **Runtime → Disconnect and delete runtime**.

### 2. Colab CLI SSH (`colab-gpu` / `external-gpu`)

Allocates a Colab GPU via `google-colab-cli` and exposes `llama-server` on `http://127.0.0.1:1236/v1` over a private SSH port-forward.

```bash
colab-gpu start --paid                    # Colab L4 (qwen4, 96k q8_0 KV)
colab-gpu start --gpu A100 --model qwen4  # explicit GPU + model
colab-gpu start --free                    # Colab T4 (qwen2.5-coder-7b)
# Or via the provider-agnostic entry point:
external-gpu start colab-l4
external-gpu start colab-a100
external-gpu start colab-t4
```

- **Orphaned sessions:** Before retrying a failed start, run `colab sessions` to check for orphaned `[?]` assignments consuming compute units or blocking new allocations. Stop them with `colab stop -s <endpoint>`.
- **Capacity timeouts:** Paid Colab GPUs can return HTTP 503 when capacity is tight. Avoid tight `--wait` loops; retry later or switch to the browser notebook / Kaggle.

### 3. Kaggle T4×2 (`kaggle-gpu`)

Runs `llama-server` across Kaggle's free dual **T4×2** (`30 GB` combined VRAM) with `--split-mode layer --tensor-split 1,1`, exposed over an auth-protected `cloudflared` tunnel with a per-session bearer API key. Requires `kaggle auth login` and Kaggle **phone verification** (see [Local CLI Installation](#local-cli-installation) below).

```bash
kaggle-gpu start --free                           # default: qwen2.5-coder-7b
kaggle-gpu start --free --model qwen2.5-coder-32b # ~19.8 GB, fits across T4x2
kaggle-gpu start --free --model qwen4             # 35B MoE split across T4x2
# Or via the provider-agnostic entry point:
external-gpu start kaggle-t4
```

- **Auto-stop:** Stops after `IDLE_STOP_MIN` minutes idle (default `20m`, polling local `/slots`).
- **Manual cancel:** Kaggle CLI v2 has no cancel-run command. To stop immediately in the browser:
  `https://www.kaggle.com/code/<username>/external-gpu-serve` → **`⋮`** (top-right next to Download) → **View versions** → **`⋮`** on the running version → **Cancel**.

## Permanent ngrok URL Setup (Colab Secrets)

Without a static tunnel, every notebook restart generates a new random URL and API key. Set up a free permanent ngrok URL once:

- **Sign up:** <https://ngrok.com/>
- **Authtoken:** <https://dashboard.ngrok.com/get-started/your-authtoken>
- **Free static domain:** <https://dashboard.ngrok.com/domains>

In Colab, open the **Secrets** panel (key icon in the left sidebar), add these entries, and toggle **Notebook access** **ON** for each:

| Secret name | Required | Value |
|---|---|---|
| `NGROK_AUTHTOKEN` | Yes (for ngrok) | Your authtoken from the ngrok dashboard |
| `NGROK_DOMAIN` | Yes (for ngrok) | `<your-domain>.ngrok-free.dev` (no `https://` or `/v1` needed) |
| `EGPU_API_KEY` | Recommended | `egpu-<your-fixed-key>` (keeps the bearer key stable across restarts) |
| `HF_TOKEN` | Optional | Hugging Face token (only needed for gated models) |

### Tunnel fallback priority

Cell 4 in `colab_serve.ipynb` picks the first configured option:

1. **ngrok static domain** (`NGROK_AUTHTOKEN` + `NGROK_DOMAIN`)
2. **Named Cloudflare Tunnel** (`CF_TUNNEL_TOKEN` + `CF_TUNNEL_URL`)
3. **Cloudflare Quick Tunnel** (ephemeral `trycloudflare.com` URL — sync locally with `external-gpu sync-banner`)

### Troubleshooting Colab Secrets & ngrok

- **`Notebook access` toggles reset on upload:** Uploading a new copy of `colab_serve.ipynb` creates a separate notebook in Colab, so you must re-enable **Notebook access** for each secret.
- **Check secrets safely (never print values):**
  ```python
  from google.colab import userdata

  for name in ("NGROK_AUTHTOKEN", "NGROK_DOMAIN", "EGPU_API_KEY"):
      try:
          v = userdata.get(name)
          print(name, "len=" + str(len(v)) if isinstance(v, str) else type(v).__name__)
      except Exception as e:
          print(name, "ERROR:", type(e).__name__)
  ```
- **`field domain not found in type config.Endpoint`:** ngrok v3 replaced `domain=` with `url=`. Cell 4 already passes `url=f"https://{NGROK_DOMAIN}"` (with a fallback to `domain=` for older agents).
- **`Authtoken already set` on re-run:** Safe to ignore; Cell 4 already catches and ignores this error when re-running.
- **`ERR_NGROK_3200` (endpoint offline):** Nothing is listening on your static domain — either Cell 4 is not currently running, the runtime disconnected, or Cell 4 fell back to a Cloudflare Quick Tunnel because a secret was missing or inaccessible.

## Local CLI Installation

### 1. Install `uv`

- **Linux / macOS / WSL2:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install astral-sh.uv
  ```

### 2. Install provider CLIs

```bash
uv tool install google-colab-cli
uv tool install kaggle
```

*(Also install `jq`, `curl`, and `ssh` — on Ubuntu/WSL2: `sudo apt install -y jq curl openssh-client`; on macOS: `brew install jq`.)*

### 3. Sign in

```bash
# Google Colab (opens browser OAuth)
colab usage

# Kaggle (opens browser OAuth — no kaggle.json needed)
kaggle auth login
# If an older ~/.kaggle/kaggle.json shadows OAuth in Kaggle CLI v2+, rename it:
# mv ~/.kaggle/kaggle.json ~/.kaggle/kaggle.json.bak
```

*(For Colab SSH tunneling, ensure `~/.ssh/id_ed25519.pub` exists; run `ssh-keygen -t ed25519` if not. For Kaggle GPU + Internet, enable **phone verification** in Kaggle account settings.)*

### 4. Clone and install

```bash
git clone https://github.com/theAfricanQuant/external-gpu.git
cd external-gpu
./install.sh
```

On **Windows**, run steps 1–4 inside **WSL2** (recommended; apps reach `http://127.0.0.1:1236/v1` via localhost forwarding), or call `.\external-gpu.ps1 ensure auto`.

## Automatic fallback (`ensure auto`)

```bash
external-gpu ensure auto
```

Checks which providers are signed in and walks **`FALLBACK_CHAIN`**:

`colab-l4:qwen4` → `kaggle-t4:qwen2.5-coder-32b` → `colab-t4:qwen2.5-coder-7b`

- **Neither signed in:** Exits cleanly with the exact install + sign-in commands.
- **Only Kaggle signed in:** Uses free **Kaggle T4×2**.
- **Only Colab signed in:** Skips Kaggle entries.
- **Colab L4 unavailable / low balance:** Falls back to free **Kaggle T4×2** (`30 GB` VRAM), then **Colab T4** (`15 GB` VRAM, `qwen2.5-coder-7b`).

## Common commands

```bash
external-gpu ensure auto                  # smart auth check + fallback chain
external-gpu status                       # human-readable status (balance, PIDs, endpoint)
external-gpu status --json                # machine-readable status
external-gpu health                       # prints ok (exit 0) or down (exit 1)
external-gpu profiles                     # list GPU profiles
external-gpu models                       # list model keys + active FALLBACK_CHAIN
external-gpu sync-banner [file]           # sync colab_serve.ipynb READY banner to Pi + OpenCode
external-gpu sync-pi                      # manually sync ~/.pi/agent/models.json
external-gpu sync-opencode                # manually sync ~/.config/opencode/opencode.json
eval "$(external-gpu env)"                # export OPENAI_BASE_URL / OPENAI_API_KEY / EXTERNAL_GPU_MODEL
external-gpu stop                         # clean shutdown (tunnel + watchdog + Colab session)
```

## Configuring Pi & OpenCode

Starting a **Colab** or **Kaggle** session with the CLI (`colab-gpu` / `kaggle-gpu`) auto-syncs whichever clients are installed without overwriting your other providers. If you use a **Cloudflare Quick Tunnel** from `colab_serve.ipynb`, run `external-gpu sync-banner` to update both configs automatically. Set `AUTO_SYNC=0` in `~/.config/external-gpu/config.env` to disable auto-sync, or `pi` / `opencode` to sync only one.

### Pi (`~/.pi/agent/models.json`)

Add `providers.external-gpu` (use `"baseUrl": "http://127.0.0.1:1236/v1"` and `"apiKey": "local"` if using **Colab CLI SSH**):

```json
{
  "providers": {
    "external-gpu": {
      "api": "openai-completions",
      "baseUrl": "https://<your-domain>.ngrok-free.dev/v1",
      "apiKey": "egpu-<your-fixed-key>",
      "models": [
        {
          "id": "qwen4-35b-a3b-uncensored-heretic-v3",
          "name": "qwen4-35b-a3b-uncensored-heretic-v3 (Colab L4)",
          "contextWindow": 98304,
          "maxTokens": 16384,
          "input": ["text"],
          "reasoning": true
        }
      ]
    }
  }
}
```

Launch Pi:

```bash
pi --provider external-gpu --model qwen4-35b-a3b-uncensored-heretic-v3
# For Kaggle T4x2 (auto-synced as kaggle-gpu):
pi --provider kaggle-gpu --model qwen2.5-coder-32b-instruct
```

### OpenCode (`~/.config/opencode/opencode.json`)

Add `provider.external-gpu` (use `"baseURL": "http://127.0.0.1:1236/v1"` and `"apiKey": "local"` if using **Colab CLI SSH**):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "external-gpu": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "External GPU (Colab L4)",
      "options": {
        "baseURL": "https://<your-domain>.ngrok-free.dev/v1",
        "apiKey": "egpu-<your-fixed-key>"
      },
      "models": {
        "qwen4-35b-a3b-uncensored-heretic-v3": {
          "name": "qwen4-35b-a3b-uncensored-heretic-v3 (Colab L4)",
          "limit": {
            "context": 98304,
            "output": 16384
          }
        }
      }
    }
  }
}
```

Launch OpenCode:

```bash
opencode -m external-gpu/qwen4-35b-a3b-uncensored-heretic-v3
# For Kaggle T4x2 (auto-synced as kaggle-gpu):
opencode -m kaggle-gpu/qwen2.5-coder-32b-instruct
```

### Any other OpenAI-compatible client (Hermes, `curl`, Python SDK)

```bash
eval "$(external-gpu env)"
```

## Built-in models & profiles

| Profile | GPU | Default Model | Context |
|---|---|---|---|
| `colab-l4` (default) | Colab L4 (24 GB paid) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-Q3_K_XL`) | `98304` (`q8_0` KV) |
| `colab-a100` | Colab A100 (40/80 GB) | Same as `colab-l4` | `98304` (`q8_0` KV) |
| `kaggle-t4` | Kaggle T4×2 (30 GB free) | `Qwen/Qwen2.5-Coder-32B-Instruct-GGUF` (`Q4_K_M`, via `auto`) / `Qwen2.5-Coder-7B` (`kaggle-gpu start --free`) | `32768` |
| `colab-t4` | Colab T4 (15 GB free) | `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M`) | `32768` |

Additional model keys available with `--model <key>`: `qwen3.8-27b-heretic` (`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`, `Q4_K_M`, ~15.4 GiB, L4/A100, ctx `32768`), `gemma-4-26b-a4b-heretic` (`smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF`, `v2-Heretic-F16-UD-IQ4_XS`, ~13.0 GiB, L4/T4×2, ctx `65536`), `gemma-4-13b-a4b-heretic` (`smoothovalrock/Gemma-4-13B-A4B-Plato-v1-Heretic-Uncensored-GGUF`, `v2-Heretic-F16-UD-Q4_K_M`, ~8.7 GiB, T4/L4, ctx `32768`), `inkling-2-mini`, `qwen2.5-coder-14b`. Customize defaults, ports, `IDLE_STOP_MIN` (default `20m`), `RETRY_DELAY_SEC`, or `FALLBACK_CHAIN` in `~/.config/external-gpu/config.env` (copied from [config.env.example](config.env.example)).
