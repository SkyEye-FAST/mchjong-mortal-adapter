# Deployment & Configuration Guide

This guide covers deploying standalone release bundles, running from source,
exporting checkpoints, and configuring `adapter.toml`.

## Standalone Release Bundle (Recommended)

Download the pre-built Windows (`.zip`) or Linux (`.tar.gz`) archive from GitHub
Releases (built by [`.github/workflows/release.yml`](../.github/workflows/release.yml)),
or create one locally using `scripts/build_standalone.py --archive`.

Target directory layout:

```text
mchjong-mortal-adapter/
  mchjong-mortal-adapter.exe   # (or `mchjong-mortal-adapter` on Linux)
  adapter.toml                 # copy from adapter.example.toml and customize
  models/riichi/               # bundled sample ONNX models, metrics, LICENSE, NOTICE
  runtime/                     # host native extensions and your ONNX weights
```

1. **Create configuration**: copy [`adapter.example.toml`](../adapter.example.toml)
   to `adapter.toml` next to the executable (auto-discovered on startup, or pass
   `--config path/to/adapter.toml`).
2. **Place runtime assets**: put host-compiled native extensions (`libriichi`
   for 4p, `libriichi3p` for 3p v4, or `libriichi_sanma` for 3p v5) and your
   `.onnx` models under `runtime/` matching the paths in `adapter.toml`.
3. **Start one worker process** (a single process loads each model once and
   shares it safely across seats):

   ```powershell
   # Windows
   .\mchjong-mortal-adapter.exe --config .\adapter.toml --host 127.0.0.1 --port 8791
   ```

   ```bash
   # Linux
   ./mchjong-mortal-adapter --config ./adapter.toml --host 127.0.0.1 --port 8791
   ```

4. **Non-loopback security**: configure `server.auth_token`, pass
   `--auth-token <token>`, or set `MCHJONG_ADAPTER_AUTH_TOKEN` to a nonempty
   ASCII bearer token without whitespace (`[A-Za-z0-9._~+/-]+=*`). When set,
   `/v1/bots` and `/v1/decisions` require `Authorization: Bearer <token>`,
   while `/v1/health` remains open.
5. **Check readiness**:
   - `GET http://127.0.0.1:8791/v1/health` → `{"protocol_version":1,"status":"ready","bots":...}`
   - `GET http://127.0.0.1:8791/v1/bots` → registered bot IDs, player counts, and presets.

## Run from Source (`uv` + Python 3.11)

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

- **Automated setup helper** (keeps existing `adapter.toml` and runtimes unless `--force` is given):

  ```powershell
  uv run python scripts\setup_runtime.py --runtime-dir runtime --mortal-checkout path\to\Mortal --config-out adapter.toml
  ```

### Export PyTorch Checkpoints to ONNX

Use `scripts/export_onnx.py` (with automatic PyTorch vs ONNX numerical parity checks):

```powershell
uv sync --locked --group export
uv run --group export python scripts\export_onnx.py --players 4 --mortal-checkout path\to\Mortal --model path\to\mortal.pth --libriichi-path path\to\libriichi4 --output runtime\models\mortal-4p.onnx
uv run --group export python scripts\export_onnx.py --players 3 --sanma-runtime path\to\sanma_runtime --output runtime\models\mortal-3p.onnx
uv run --group export python scripts\export_onnx.py --players 3 --version 5 --mortal-checkout path\to\mortal-sanma --model path\to\mortal.pth --libriichi-path path\to\libriichi_sanma --module-name libriichi_sanma --output runtime\models\mortal-3p-v5.onnx
```

### Build `libriichi_sanma` for `mortal-3p-v5-onnx`

Rename the `#[pymodule]` entry function in your `Mateces/mortal-sanma` (`bf69bc32`) checkout to `libriichi_sanma`, set `PYO3_PYTHON` to your target CPython 3.11 interpreter, and run:

```bash
cargo build --manifest-path libriichi/Cargo.toml --locked --release --lib
```

Copy `target/release/libriichi.dll` to `runtime/libriichi_sanma/libriichi_sanma.pyd` on Windows, or `target/release/liblibriichi.so` to `runtime/libriichi_sanma/libriichi_sanma.so` on Linux.

## Configuration (`adapter.toml`)

See [`adapter.example.toml`](../adapter.example.toml) for a complete annotated example.

### `[server]` options

| Key | Default | Description |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Bind address (`--host` overrides) |
| `port` | `8791` | Listening port (`--port` overrides) |
| `log_level` | `"info"` | `debug`, `info`, `warning`, or `error` (`--log-level` overrides) |
| `session_ttl_seconds` | `1800` | Idle session eviction timeout in seconds |
| `auth_token` | unset | Optional ASCII Bearer token (`--auth-token` / `MCHJONG_ADAPTER_AUTH_TOKEN`) |

### `[[bots]]` kinds

| `kind` | Players | Required settings |
| --- | --- | --- |
| `mortal-4p-onnx` | 4 | `model_path` (`.onnx`), `libriichi_path` (`libriichi`) |
| `akagi-3p-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path` (`libriichi3p`) |
| `mortal-3p-v5-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path`, `module_name = "libriichi_sanma"` |
| `mortal-4p` | 4 | PyTorch extra, `mortal_checkout`, `model_path` (`.pth`), `libriichi_path`, `device` |
| `akagi-3p` | 3 | PyTorch extra, `runtime_path`, `device` |
| `mjai-subprocess` | 3 or 4 | `command`, optional `cwd`, `timeout_seconds`, `include_can_act` |

## Bundled Sample Models

Standalone release archives include two lightweight Apache-2.0 ONNX policies under `models/riichi/`:

| Players | Model | Input `obs` | Output `logits` | Evaluation |
| --- | --- | --- | --- | --- |
| 3 | [`riichi-3p.onnx`](../models/riichi/riichi-3p.onnx) | `[N, 37, 27]` | `[N, 60]` | [Three-player results](../models/riichi/riichi-3p.json) |
| 4 | [`riichi-4p.onnx`](../models/riichi/riichi-4p.onnx) | `[N, 39, 34]` | `[N, 82]` | [Four-player results](../models/riichi/riichi-4p.json) |

These sample float32 graphs (opset 17) accept dynamic batch size `N` and output raw action logits in a compact channel-major native layout that is separate from the adapter's Mortal backends. See [`models/riichi/LICENSE`](../models/riichi/LICENSE) and [`models/riichi/NOTICE`](../models/riichi/NOTICE) for licensing and attribution details.
