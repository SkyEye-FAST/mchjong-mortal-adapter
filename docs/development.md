# Development

The test suite exercises protocol translation, configuration loading, auth, installers, and release packaging against fast test doubles so it runs without local weights or Rust toolchains.

## Running Unit Tests

```powershell
uv sync --locked --group dev
uv run pytest -q
```

## Packaging and Release Verification

```powershell
uv build
uv sync --locked --group build
uv run --group build python scripts\build_standalone.py --archive
uv run python scripts\build_standalone.py --verify-archive dist\mchjong-mortal-adapter.zip
```

`--verify-archive` checks the frozen runtime and the allowlisted Mortal v4 policies in `models/mortal/`. The archive rejects other model weights, sample datasets, and stray native libraries.

## Real-Model Smoke Check

Once `adapter.toml` points to real weights and host native extensions, verify multi-hand inference end-to-end:

```powershell
uv run python smoke\real_models.py --config path\to\adapter.toml
```
