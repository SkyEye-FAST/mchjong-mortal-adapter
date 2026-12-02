# Development & Packaging

## Run Unit Tests

The default pytest suite exercises protocol translation, configuration validation, auth, session isolation, ONNX loading, and release archive verification using lightweight test doubles:

```powershell
uv sync --locked --group dev
uv run pytest -q
```

## Build Python Distribution & Standalone Bundle

Build Python sdist/wheel artifacts:

```powershell
uv build
```

Build and verify the standalone bundle (including `models/riichi/` while rejecting any unallowlisted weights or external native binaries):

```powershell
uv sync --locked --group build
uv run --group build python scripts\build_standalone.py --archive
uv run python scripts\build_standalone.py --verify-archive dist\mchjong-mortal-adapter.zip
```

On Linux, pass `dist/mchjong-mortal-adapter.tar.gz` to `--verify-archive`.

## Run Real-Model Smoke Check

After provisioning local weights and host native extensions in `adapter.toml`, verify multi-hand inference end-to-end:

```powershell
uv run python smoke\real_models.py --config path\to\adapter.toml
```
