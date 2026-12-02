# MChjong Mortal Adapter

Local HTTP inference service for MChjong Riichi bots across 3-player and 4-player tables. A single process keeps configured ONNX Runtime (default), PyTorch, or `mjai-subprocess` backends loaded in memory while keeping each table seat isolated.

## Installation

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/SkyEye-FAST/mchjong-mortal-adapter/main/install.ps1 | iex
```

**Linux / macOS:**

```sh
curl -fsSL https://raw.githubusercontent.com/SkyEye-FAST/mchjong-mortal-adapter/main/install.sh | sh
```

**With `uv`:**

```sh
uv tool install git+https://github.com/SkyEye-FAST/mchjong-mortal-adapter.git
```

The standalone installers pick the matching platform release archive, verify its checksum when available, configure `PATH`, and preserve existing `adapter.toml` and `runtime/` files on upgrade.

## Quick Start

Copy [`adapter.example.toml`](adapter.example.toml) to `adapter.toml` beside the executable, place your host native extensions (`libriichi`, `libriichi3p`, or `libriichi_sanma`) and exported `.onnx` weights in `runtime/`, and start the server:

```powershell
mchjong-mortal-adapter --config adapter.toml --port 8791
```

Then confirm `/v1/health` reports ready:

```sh
curl http://127.0.0.1:8791/v1/health
```

## Sample Models

Standalone releases bundle two lightweight Apache-2.0 sample ONNX policies (`models/riichi/riichi-3p.onnx` and `riichi-4p.onnx`) alongside evaluation summaries as example artifacts separate from Mortal checkpoints. See [`models/riichi/LICENSE`](models/riichi/LICENSE), [`models/riichi/NOTICE`](models/riichi/NOTICE), and [Bundled Sample Models](docs/deployment.md#bundled-sample-models).

## Documentation

- [Deployment and Configuration](docs/deployment.md) — installer options, manual layout, ONNX export, host extensions, and `adapter.toml`.
- [HTTP API](docs/api.md) — endpoints, session replay, error codes, and `mjai-subprocess`.
- [Development](docs/development.md) — unit tests, standalone archives, and real-model smoke checks.
- [`adapter.example.toml`](adapter.example.toml) — annotated starting configuration.

## License

The adapter is licensed under `AGPL-3.0-or-later` ([`LICENSE`](LICENSE)). Bundled policies under `models/riichi/` are licensed under `Apache-2.0`; external runtimes and user checkpoints keep their own licenses.
