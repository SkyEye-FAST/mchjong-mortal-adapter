# Deployment and Configuration

Deployments run either from pre-built standalone archives or directly from a Python 3.11 source checkout with `uv`. Both modes read the same `adapter.toml` configuration and load ONNX Runtime models by default.

## One-Line Installers

Pre-built bundles target **`windows-x64`**, **`linux-x64`**, **`linux-arm64`**, and **`macos-arm64`**. On other platforms, install directly from source with `uv tool install git+https://github.com/SkyEye-FAST/mchjong-mortal-adapter.git`. Both installers verify `SHA256SUMS.txt` when published and keep your `adapter.toml` and `runtime/` folder intact across upgrades.

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/SkyEye-FAST/mchjong-mortal-adapter/main/install.ps1 | iex
```

**Linux / macOS:**

```sh
curl -fsSL https://raw.githubusercontent.com/SkyEye-FAST/mchjong-mortal-adapter/main/install.sh | sh
```

### Installer Environment Variables

| Variable | Applies to | Description |
| --- | --- | --- |
| `MCHJONG_REPO` | All | GitHub repository `owner/repo` (defaults to `SkyEye-FAST/mchjong-mortal-adapter`) |
| `MCHJONG_VERSION` | All | Release tag to install (defaults to `latest`) |
| `MCHJONG_INSTALL_DIR` | All | Target directory (`%LOCALAPPDATA%\mchjong-mortal-adapter` on Windows, `${XDG_DATA_HOME:-~/.local/share}/mchjong-mortal-adapter` on Unix) |
| `MCHJONG_BIN_DIR` | Linux / macOS | Launcher directory (defaults to `~/.local/bin`) |
| `MCHJONG_ARCHIVE_URL` | All | Explicit archive URL or `file://` path instead of GitHub Releases |
| `MCHJONG_SHA256` | All | Expected 64-hex SHA-256 digest (enforced even if `MCHJONG_NO_VERIFY=1`) |
| `MCHJONG_NO_VERIFY` | All | Set to `1` to skip automatic `SHA256SUMS.txt` lookup |
| `MCHJONG_NO_MODIFY_PATH` | Windows | Set to `1` to skip adding `MCHJONG_INSTALL_DIR` to User `PATH` |

## Manual Standalone Layout

If you extract a release archive yourself, place your config and runtime files alongside the executable:

```text
mchjong-mortal-adapter/
  mchjong-mortal-adapter.exe   # (`mchjong-mortal-adapter` on Linux/macOS)
  adapter.toml                 # copy from adapter.example.toml
  models/mortal/               # bundled Mortal v4 ONNX weights, LICENSE, NOTICE
  runtime/libriichi4/          # host extension for the four-player backend
  runtime/libriichi3p/         # host extension for the three-player backend
```

1. Copy [`adapter.example.toml`](../adapter.example.toml) to `adapter.toml` next to the executable (discovered automatically on startup, or pass `--config`).
2. Copy the CPython 3.11 extension matching your OS and architecture from the `libriichi/` directory of each [upstream Mortal release archive](https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/tag/v0.1.0). Put the file from `release4p.zip` in `runtime/libriichi4/` and the file from `release3p.zip` in `runtime/libriichi3p/`. Preserve the file names. For a target without a prebuilt binary, supply a compatible host build.
3. Keep the server running as a single Uvicorn worker process so loaded models stay shared in memory across tables rather than duplicated per worker:

   ```powershell
   .\mchjong-mortal-adapter.exe --config .\adapter.toml --host 127.0.0.1 --port 8791
   ```

   ```sh
   ./mchjong-mortal-adapter --config ./adapter.toml --host 127.0.0.1 --port 8791
   ```

4. When binding beyond loopback, configure a nonempty ASCII bearer token (`[A-Za-z0-9._~+/-]+=*`) via `server.auth_token`, `--auth-token`, or `MCHJONG_ADAPTER_AUTH_TOKEN`. `/v1/health` remains unauthenticated while `/v1/bots` and `/v1/decisions` require `Authorization: Bearer <token>`.

## Running from Source (`uv` + Python 3.11)

- **Default ONNX Runtime**:

  ```powershell
  uv sync --locked
  uv run mchjong-mortal-adapter --config adapter.toml
  ```

- **Optional PyTorch backends**:

  ```powershell
  uv sync --locked --extra torch
  uv run --extra torch mchjong-mortal-adapter --config adapter.toml
  ```

- **Setup helper** (`scripts/setup_runtime.py` preserves existing `adapter.toml` and runtimes unless `--force` is passed):

  ```powershell
  uv run python scripts\setup_runtime.py --runtime-dir runtime --mortal-checkout path\to\Mortal --config-out adapter.toml
  ```

### Exporting PyTorch Checkpoints to ONNX

`scripts/export_onnx.py` exports `.pth` checkpoints and checks PyTorch vs ONNX numerical parity automatically before writing the output file:

```powershell
uv sync --locked --group export
uv run --group export python scripts\export_onnx.py --players 4 --mortal-checkout path\to\Mortal --model path\to\mortal.pth --libriichi-path path\to\libriichi4 --output runtime\models\mortal-4p.onnx
uv run --group export python scripts\export_onnx.py --players 3 --sanma-runtime path\to\sanma_runtime --output runtime\models\mortal-3p.onnx
uv run --group export python scripts\export_onnx.py --players 3 --version 5 --mortal-checkout path\to\mortal-sanma --model path\to\mortal.pth --libriichi-path path\to\libriichi_sanma --module-name libriichi_sanma --output runtime\models\mortal-3p-v5.onnx
```

### Building `libriichi_sanma` for `mortal-3p-v5-onnx`

Compile `libriichi_sanma` on the target host so it matches your OS and CPython 3.11 ABI. In a `Mateces/mortal-sanma` (`bf69bc32`) checkout, rename the `#[pymodule]` entry function to `libriichi_sanma`, set `PYO3_PYTHON` to Python 3.11, run `cargo build --manifest-path libriichi/Cargo.toml --locked --release --lib`, and copy `libriichi.dll` to `runtime/libriichi_sanma/libriichi_sanma.pyd` (Windows) or `liblibriichi.so` to `runtime/libriichi_sanma/libriichi_sanma.so` (Linux).

## Configuration (`adapter.toml`)

See [`adapter.example.toml`](../adapter.example.toml) for a full starting template.

### `[server]` options

| Key | Default | Description |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Bind address (`--host` overrides) |
| `port` | `8791` | Listening port (`--port` overrides) |
| `log_level` | `"info"` | `debug`, `info`, `warning`, or `error` (`--log-level` overrides) |
| `session_ttl_seconds` | `1800` | Idle session eviction timeout in seconds |
| `auth_token` | unset | Optional ASCII Bearer token (`--auth-token` / `MCHJONG_ADAPTER_AUTH_TOKEN`) |

### `[[bots]]` backend kinds

| `kind` | Players | Required settings |
| --- | --- | --- |
| `mortal-4p-onnx` | 4 | `model_path` (`.onnx`), `libriichi_path` (`libriichi`) |
| `mortal-3p-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path` (`libriichi3p`) |
| `mortal-3p-v5-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path`, `module_name = "libriichi_sanma"` |
| `mortal-4p` | 4 | PyTorch extra, `mortal_checkout`, `model_path` (`.pth`), `libriichi_path`, `device` |
| `akagi-3p` | 3 | PyTorch extra, `runtime_path`, `device` |
| `mjai-subprocess` | 3 or 4 | `command`, optional `cwd`, `timeout_seconds`, `include_can_act` |

## Bundled Mortal v4 Models

Standalone archives include two Mortal v4 policies under `models/mortal/`.

| Players | Model | Input `obs` | Output `va` |
| --- | --- | --- | --- |
| 3 | [`mortal-3p.onnx`](../models/mortal/mortal-3p.onnx) | `[N, 775, 34]` | `[N, 45]` |
| 4 | [`mortal-4p.onnx`](../models/mortal/mortal-4p.onnx) | `[N, 1012, 34]` | `[N, 47]` |

Both graphs use float32, ONNX opset 17, and a dynamic batch dimension. The output contains the value followed by action advantages. The adapter applies the legal-action mask and computes the Q values. See the [model notice](../models/mortal/NOTICE) for provenance.
