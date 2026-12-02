# MChjong Mortal Adapter

A persistent local HTTP inference service for MChjong Riichi bots. It handles MChjong protocol translation, MJAI event normalization, and isolated per-seat sessions across 3-player and 4-player backends using ONNX Runtime (default), optional PyTorch, or external MJAI subprocesses.

## Quick Start

### Standalone Bundle

1. Download the Windows (`.zip`) or Linux (`.tar.gz`) bundle from [GitHub Releases](.github/workflows/release.yml) (or build it locally).
2. Copy [`adapter.example.toml`](adapter.example.toml) to `adapter.toml` next to the executable and place your platform native extensions and `.onnx` weights under `runtime/`.
3. Start the server:

   ```powershell
   .\mchjong-mortal-adapter.exe --config .\adapter.toml --port 8791
   ```

4. Check `GET http://127.0.0.1:8791/v1/health` → `{"protocol_version":1,"status":"ready","bots":...}`.

### From Source (`uv` + Python 3.11)

```powershell
uv sync --locked
uv run mchjong-mortal-adapter --config adapter.toml
```

## Sample Models (`models/riichi/`)

Standalone release archives include two lightweight Apache-2.0 sample ONNX policies (`riichi-3p.onnx` and `riichi-4p.onnx`) with evaluation metrics for reference use. See [`models/riichi/LICENSE`](models/riichi/LICENSE), [`models/riichi/NOTICE`](models/riichi/NOTICE), and [Bundled Sample Models](docs/deployment.md#bundled-sample-models).

## Documentation

- [Deployment & Configuration Guide](docs/deployment.md) — standalone bundles, `adapter.toml`, source setup, ONNX export, and host native extension builds.
- [HTTP API & Subprocess Protocol](docs/api.md) — `/v1/health`, `/v1/bots`, `/v1/decisions`, session lifecycle, error codes, and `mjai-subprocess`.
- [Development & Packaging](docs/development.md) — tests, `uv build`, standalone archive creation/verification, and real-model smoke checks.
- [`adapter.example.toml`](adapter.example.toml) — annotated sample configuration.

## License

- Adapter code: `AGPL-3.0-or-later` ([`LICENSE`](LICENSE)).
- Bundled sample models in `models/riichi/`: `Apache-2.0` ([`models/riichi/LICENSE`](models/riichi/LICENSE)).
