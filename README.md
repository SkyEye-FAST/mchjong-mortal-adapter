# MChjong Mortal Adapter

A persistent local HTTP inference service for MChjong Riichi bots. The adapter
owns the MChjong HTTP contract, MJAI event translation, and isolated table-seat
sessions across four-player and three-player backends using ONNX Runtime
(default), optional PyTorch, or external MJAI subprocesses.

## Overview

- **Protocol ownership**: translates MChjong physical tile IDs and event
  history into normalized MJAI frames and maps model actions back into
  server-issued `legal_actions` indices.
- **Pluggable backends**: supports ONNX Runtime (`mortal-4p-onnx`,
  `akagi-3p-onnx`, `mortal-3p-v5-onnx`), optional PyTorch (`mortal-4p`,
  `akagi-3p`), and custom line-delimited JSON bots (`mjai-subprocess`).
- **Session isolation**: maintains independent per-seat state keyed by
  `(table_id, session_id, seat, bot_id)` with prefix replay verification and
  automatic 30-minute idle eviction.

## Bundled sample models (`models/riichi/`)

Standalone release archives include sample Apache-2.0 ONNX policies under
`models/riichi/` for lightweight reference use:

| Players | Model | Input `obs` | Output `logits` | Evaluation |
| --- | --- | --- | --- | --- |
| 3 | [riichi-3p.onnx](models/riichi/riichi-3p.onnx) | `[N, 37, 27]` | `[N, 60]` | [Three-player results](models/riichi/riichi-3p.json) |
| 4 | [riichi-4p.onnx](models/riichi/riichi-4p.onnx) | `[N, 39, 34]` | `[N, 82]` | [Four-player results](models/riichi/riichi-4p.json) |

These sample float32 ONNX graphs (opset 17) accept dynamic batch size `N` and
output raw action scores in a compact channel-major native layout that is
separate from the adapter's Mortal backends. See the accompanying
[license](models/riichi/LICENSE) and [notice](models/riichi/NOTICE) for
redistribution terms.

## Deployment

### 1. Standalone release bundle (recommended)

Download the pre-built Windows (`.zip`) or Linux (`.tar.gz`) bundle from GitHub
Releases (built by [`.github/workflows/release.yml`](.github/workflows/release.yml)),
or build one locally with `scripts/build_standalone.py --archive`.

Target directory layout:

```text
mchjong-mortal-adapter/
  mchjong-mortal-adapter.exe   # (or `mchjong-mortal-adapter` on Linux)
  adapter.toml                 # copy from adapter.example.toml and edit
  models/riichi/               # bundled sample ONNX models, metrics, LICENSE, NOTICE
  runtime/                     # place your host native extensions and ONNX weights here
```

1. **Copy configuration**: copy [adapter.example.toml](adapter.example.toml) to
   `adapter.toml` next to the executable (auto-discovered on startup, or pass
   `--config path/to/adapter.toml`).
2. **Provision runtime assets**: place your compiled platform native extensions
   (`libriichi` for 4p, `libriichi3p` for 3p v4, or `libriichi_sanma` for 3p v5)
   and exported `.onnx` weights under `runtime/` matching the paths in
   `adapter.toml`.
3. **Start the service** (keep a single worker process so each model loads once):

   ```powershell
   # Windows
   .\mchjong-mortal-adapter.exe --config .\adapter.toml --host 127.0.0.1 --port 8791
   ```

   ```bash
   # Linux
   ./mchjong-mortal-adapter --config ./adapter.toml --host 127.0.0.1 --port 8791
   ```

4. **Security for non-loopback deployments**: set `server.auth_token`, pass
   `--auth-token <token>`, or export `MCHJONG_ADAPTER_AUTH_TOKEN` using a
   nonempty ASCII bearer token without whitespace (`[A-Za-z0-9._~+/-]+=*`).
   When enabled, `/v1/bots` and `/v1/decisions` require
   `Authorization: Bearer <token>`, while `/v1/health` remains open.
5. **Verify readiness**:
   - `GET http://127.0.0.1:8791/v1/health` returns `{"protocol_version":1,"status":"ready","bots":...}`
   - `GET http://127.0.0.1:8791/v1/bots` lists loaded bot IDs, player counts, and presets.

### 2. Run from source (`uv` + Python 3.11)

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

- **Automated runtime setup helper**:

  ```powershell
  uv run python scripts\setup_runtime.py --runtime-dir runtime --mortal-checkout path\to\Mortal --config-out adapter.toml
  ```

  Existing `adapter.toml` files and extracted runtimes are preserved unless
  `--force` is passed.

- **Export PyTorch checkpoints to ONNX** (with automatic PyTorch vs ONNX parity check):

  ```powershell
  uv sync --locked --group export
  uv run --group export python scripts\export_onnx.py --players 4 --mortal-checkout path\to\Mortal --model path\to\mortal.pth --libriichi-path path\to\libriichi4 --output runtime\models\mortal-4p.onnx
  uv run --group export python scripts\export_onnx.py --players 3 --sanma-runtime path\to\sanma_runtime --output runtime\models\mortal-3p.onnx
  uv run --group export python scripts\export_onnx.py --players 3 --version 5 --mortal-checkout path\to\mortal-sanma --model path\to\mortal.pth --libriichi-path path\to\libriichi_sanma --module-name libriichi_sanma --output runtime\models\mortal-3p-v5.onnx
  ```

- **Build `libriichi_sanma` for `mortal-3p-v5-onnx` on the target host**:

  Rename the `#[pymodule]` entry function to `libriichi_sanma`, set
  `PYO3_PYTHON` to your target CPython 3.11 interpreter, and run
  `cargo build --manifest-path libriichi/Cargo.toml --locked --release --lib`.
  Copy `target/release/libriichi.dll` to `runtime/libriichi_sanma/libriichi_sanma.pyd`
  on Windows, or `target/release/liblibriichi.so` to
  `runtime/libriichi_sanma/libriichi_sanma.so` on Linux.

## Configuration (`adapter.toml`)

See [adapter.example.toml](adapter.example.toml) for a complete template.

### `[server]` options

| Key | Default | Description |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Bind address (`--host` overrides) |
| `port` | `8791` | Listening port (`--port` overrides) |
| `log_level` | `"info"` | `debug`, `info`, `warning`, or `error` (`--log-level` overrides) |
| `session_ttl_seconds` | `1800` | Idle session eviction timeout in seconds |
| `auth_token` | unset | Optional ASCII Bearer token (`--auth-token` / `MCHJONG_ADAPTER_AUTH_TOKEN`) |

### `[[bots]]` kinds

| `kind` | Players | Runtime requirements |
| --- | --- | --- |
| `mortal-4p-onnx` | 4 | `model_path` (`.onnx`), `libriichi_path` (`libriichi`) |
| `akagi-3p-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path` (`libriichi3p`) |
| `mortal-3p-v5-onnx` | 3 | `model_path` (`.onnx`), `libriichi_path`, `module_name = "libriichi_sanma"` |
| `mortal-4p` | 4 | PyTorch extra, `mortal_checkout`, `model_path` (`.pth`), `libriichi_path`, `device` |
| `akagi-3p` | 3 | PyTorch extra, `runtime_path`, `device` |
| `mjai-subprocess` | 3 or 4 | `command`, optional `cwd`, `timeout_seconds`, `include_can_act` |

For `mjai-subprocess`, one child process is spawned per seat hand. It receives
one JSON object per stdin line and must flush one JSON object per line on
stdout (including `{"type":"none"}` when no action is taken). Omitting `cwd`
starts the child in the directory containing `adapter.toml`.

## HTTP API

- `GET /v1/health`: returns `{"protocol_version": 1, "status": "ready", "bots": <count>}`.
- `GET /v1/bots`: returns registered bots with `id`, `name`, `player_count`, and `presets` (`TENHOU_4` / `TENHOU_3`).
- `POST /v1/decisions`: accepts one authorized decision request and returns the chosen `action_index` into `legal_actions`.

Example request payload:

```json
{
  "protocol_version": 1,
  "bot_id": "mortal-4p",
  "preset": "TENHOU_4",
  "table_id": "00000000-0000-0000-0000-000000000001",
  "session_id": "00000000-0000-0000-0000-000000000011",
  "hand_number": 0,
  "seat": 0,
  "player_count": 4,
  "decision": 12,
  "opening": {
    "round": 0,
    "dealer": 0,
    "honba": 0,
    "riichi_sticks": 0,
    "scores": [25000, 25000, 25000, 25000],
    "hand": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
    "dora_marker": 108
  },
  "events": [{"kind": "DRAW", "seat": 0, "tile": 52}],
  "legal_actions": [
    {"type": "DISCARD", "tiles": [0]},
    {"type": "DISCARD", "tiles": [52]}
  ],
  "drawn_tile": 52,
  "focus": null,
  "melds": []
}
```

- **Tile & event conventions**: physical tile IDs use `kind * 4 + copy` with
  bit `256` set on red fives. Supported event kinds are `DRAW`, `DISCARD`,
  `RIICHI_ACCEPTED`, `DORA`, `CHI`, `PON`, `OPEN_KAN`, `CLOSED_KAN`,
  `ADDED_KAN`, and `NUKI`. Delayed open-kan `DORA` events recorded after a
  discard are ordered before the trailing `dahai` so the final normalized event
  remains actionable.
- **Sessions & status codes**: state is keyed by
  `(table_id, session_id, seat, bot_id)` (idle eviction after `session_ttl_seconds`).
  Repeated identical requests for the last decision return the cached answer.
  Errors return `400` (protocol version mismatch), `401` (invalid/missing bearer
  token), `422` (invalid request/preset), `502` (backend failure), `503`
  (backend unavailable), or `504` (subprocess timeout).

## Development & verification

```powershell
uv sync --locked --group dev
uv run pytest -q
uv build
uv run --group build python scripts\build_standalone.py --archive
uv run python scripts\build_standalone.py --verify-archive dist\mchjong-mortal-adapter.zip
uv run python smoke\real_models.py --config path\to\adapter.toml
```

On Linux, replace `.zip` with `.tar.gz` when verifying the standalone archive.

## License

This adapter is licensed under `AGPL-3.0-or-later` (see [LICENSE](LICENSE)). The
bundled sample policies in [models/riichi/](models/riichi/LICENSE) are provided
under the `Apache-2.0` license. External runtimes and user-supplied checkpoints
remain subject to their own licenses.
