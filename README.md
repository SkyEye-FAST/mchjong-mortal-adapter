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

To update, stop the service and run the same installation command again. With `uv`, use `uv tool upgrade mchjong-mortal-adapter`.

## Quick Start

Copy [`adapter.example.toml`](adapter.example.toml) to `adapter.toml` beside the executable. The config points to the bundled 3P and 4P Mortal v4 ONNX weights. Place the matching `libriichi` and `libriichi3p` extensions in `runtime/` using the [deployment guide](docs/deployment.md#manual-standalone-layout), then start the server:

```powershell
mchjong-mortal-adapter --config adapter.toml --port 8791
```

Then confirm `/v1/health` reports ready:

```sh
curl http://127.0.0.1:8791/v1/health
```

## Minecraft Server

Run the adapter on the same machine as the Minecraft server. Create `config/mchjong/bot-service.json` in the server directory:

```json
{"endpoint": "http://127.0.0.1:8791", "timeout_ms": 10000}
```

Restart the Minecraft server, open an automatic Riichi table, and select a discovered bot in the room lobby. The default bots support Tenhou and Mahjong Soul presets for their respective player counts. Keep the default scoring-award selection.

## Bundled Models

Standalone releases include 3P and 4P Mortal v4 policies exported directly from their PyTorch checkpoints. Their provenance, export verification, and license are recorded in the [model notice](models/mortal/NOTICE).

## Documentation

- [Deployment and Configuration](docs/deployment.md) — installer options, manual layout, ONNX export, host extensions, and `adapter.toml`.
- [HTTP API](docs/api.md) — endpoints, session replay, error codes, and `mjai-subprocess`.
- [Development](docs/development.md) — unit tests, standalone archives, and real-model smoke checks.
- [`adapter.example.toml`](adapter.example.toml) — annotated starting configuration.

## License

The adapter is licensed under `AGPL-3.0-or-later` ([`LICENSE`](LICENSE)). See the [bundled-model notice](models/mortal/NOTICE) for attribution and licensing. External runtimes and user checkpoints keep their own licenses.
