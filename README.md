# MChjong Mortal Adapter

A persistent local HTTP service for MChjong Riichi bot decisions. Four-player
inference loads `Brain`, `DQN`, `MortalEngine` and `libriichi.mjai.Bot` from
[Equim-chan/Mortal](https://github.com/Equim-chan/Mortal). Three-player inference
loads the external [Akagi-MjaiBot-Mortal](https://github.com/shinkuan/Akagi-MjaiBot-Mortal)
`release3p` model code, checkpoint and `libriichi3p` extension. The adapter owns
the MChjong API, mjai translation and independent table sessions. Its Mortal
model code, extensions and checkpoints come from external runtimes. The
[Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma) repository is a
source and protocol reference for sanma.

## Verified runtime inputs

| Players | Inference code and extension | Checkpoint | Format |
| --- | --- | --- | --- |
| 4 | Official Mortal [`0cff2b52982be5b1163aa9a62fb01f03ce91e0d2`](https://github.com/Equim-chan/Mortal/commit/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2), compiled `libriichi` | Akagi [`v0.1.0/release4p.zip`](https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release4p.zip), SHA-256 `757d3cceca9212e7f88e7614157bd404dd8dee682d3007428f66e02d2f6ff670` | PyTorch `mortal.pth`, version 4, 1012 observation channels, 46 actions |
| 3 | Akagi [`v0.1.0/release3p.zip`](https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release3p.zip), SHA-256 `6890345121062f2d21c3c8e688f7c641a9e92ec2ca79122be8f9cd62ebdbcf3d`; includes `model.py` and `libriichi3p` | `mortal.pth` in the same release asset | PyTorch checkpoint, version 4, 775 observation channels, 44 actions |

The Akagi hashes identify the tested release assets, whose bundled files are
the runtime inputs. The three-player backend uses the bundle's `model.py` and
its platform-specific `libriichi3p` binary. Its four-slot mjai shape is handled
at the adapter boundary. The two extensions have distinct Python module names;
both stay loaded in the same process without replacing `sys.modules` entries.

## Lightweight riichi models (ONNX)

The three- and four-player policies are standalone float32 ONNX graphs
(opset 17). They accept a dynamic batch size `N` and return raw action scores.

| Players | Model | Input `obs` | Output `logits` | Evaluation |
| --- | --- | --- | --- | --- |
| 3 | [riichi-3p.onnx](models/riichi/riichi-3p.onnx) | `[N, 37, 27]` | `[N, 60]` | [Three-player results](models/riichi/riichi-3p.json) |
| 4 | [riichi-4p.onnx](models/riichi/riichi-4p.onnx) | `[N, 39, 34]` | `[N, 82]` | [Four-player results](models/riichi/riichi-4p.json) |

Inference requires the matching channel-major observation encoder and legal
action decoder. The adapter's Mortal backends use a separate tensor layout.

Training used an isolated Colab CPU runtime through `colab-cli`. The
[trainer](training/tune_native_policy.py) fine-tunes the policy head on
single-hand simulations. It evaluates the candidate against the baseline on
matching wall seeds, rotating the candidate through every seat. The reports
show net points per hand on a separate holdout and a 95% confidence interval
computed across deals. The exporter verifies CPU ONNX Runtime logits against
PyTorch before saving the results.

Build the [simulator](training/native_tune_sim.rs) as `src/bin/native_tune_sim.rs`
inside the matching runtime crate with `cargo build --locked --release
--no-default-features --bin native_tune_sim`. Run the trainer once per player
count with the simulator path, the runtime checkout and its corresponding
folded baseline checkpoint. See the model [license](models/riichi/LICENSE) and
[notice](models/riichi/NOTICE) for redistribution terms. Standalone release
archives include `models/riichi/` alongside the executable.

## Run standalone or locally

The default runtime uses **ONNX Runtime** (`onnxruntime`). Use `--extra torch`
to run PyTorch backends or `--group export` to export `.pth` checkpoints.

### Pre-built standalone executable

GitHub Releases (built by [`.github/workflows/release.yml`](.github/workflows/release.yml))
ship **only the weight-free standalone executable bundle** (no model weights or
upstream native extensions are bundled). Extract the archive, place your own
`libriichi` / `libriichi3p` extensions and exported `.onnx` weights under
`runtime/`, and save your `adapter.toml` next to the executable (or in the
current working directory)—it will be discovered automatically on startup.

Build the standalone bundle and verify its release archive locally. On Linux,
substitute `.tar.gz` for `.zip` in the verification command.

```powershell
uv sync --locked --group build
uv run --group build python scripts\build_standalone.py --archive
uv run python scripts\build_standalone.py --verify-archive dist\mchjong-mortal-adapter.zip
```

Export `.pth` checkpoints to `.onnx` (with automatic PyTorch vs ONNX numerical parity checks) via:

```powershell
uv sync --locked --group export
uv run --group export python scripts\export_onnx.py --players 4 --mortal-checkout C:\Java\Mortal --model build\akagi4\mortal.pth --libriichi-path build\libriichi4 --output build\mortal-4p.onnx
uv run --group export python scripts\export_onnx.py --players 3 --sanma-runtime build\akagi3 --output build\mortal-3p.onnx
# Native Mateces/mortal-sanma v5 (780x34 obs, configured with kind = "mortal-3p-v5-onnx"):
uv run --group export python scripts\export_onnx.py --players 3 --version 5 --mortal-checkout R:\Java\mortal-sanma --model path\to\mortal.pth --libriichi-path path\to\libriichi_sanma --module-name libriichi_sanma --output build\mortal-3p-v5.onnx
```

### Training personal sanma v5 weights on Google Colab Pro

Open the notebook in Colab with a GPU and point `ADAPTER_DIR` at the checkout
that supplied it. The notebook uses `b40c192` on L4/A100 and `b20c192` on T4.
It builds the pinned `Mateces/mortal-sanma` revision
`bf69bc320d6072bbeae2abfdc57bf876a5bab2e3` in its own checkout.
[`training/colab_sanma_v5_train.ipynb`](training/colab_sanma_v5_train.ipynb)

- Put Tenhou `.xml` or `.xml.gz` in Drive's `raw_logs/`, put converted mjai
  `.json.gz` in `dataset/`, or set `FETCH_PHOENIX` to fetch `00b9` games. Raw
  Tenhou JSON is unsupported. Fetches report requested, discovered, collected,
  failed, and missing games. `STRICT_FETCH` requires the full requested count,
  and `MIN_DATASET_GAMES` sets the overall corpus minimum.
- A 90/10 split by unique game ID supplies disjoint GRP inputs. The corpus
  manifest records game content hashes and keys both file indices and the GRP
  checkpoint. GRP resumes up to `GRP_STEPS` and records completion with the
  manifest and checkpoint hashes. Offline and online policies use separate
  run directories keyed by the corpus, model, opponent, and training settings.
  Rerunning the offline stage resumes the saved model and optimizer and starts
  a fresh pass over the training split.
- Set `BENCHMARK_CKPT` to a fixed trained v5 checkpoint and reuse the same
  `EVAL_GAMES` for comparisons. The default seeded random opponent supports
  pipeline checks. Export evaluates the final checkpoint and any periodic
  best from the same run on the same seeds. It selects by `[6, 0, -9]` utility,
  reports average rank, and uses lower average rank to break utility ties.
  `ENABLE_AUGMENTATION` adds the pinned v5 pinzu/souzu swap to offline policy
  training and preserves red fives.
- The notebook patches both arena end conditions to 40,000 and uses the
  35,000-point starting score and 105,000-point table total in statistics. The pinned
  native state already shares four replacement draws across kan and kita. Its
  `Nukidora` handler does not offer robbed-North ron. The scripted adapter test
  verifies the HTTP `NUKI` event and the `RON` result against the supplied
  focus and legal actions. Native move generation remains the extension's job.

#### Build the deployment extension on the target host

The Linux extension produced by Colab targets Colab's architecture and
Python ABI. Build `libriichi_sanma` on the host that runs the adapter. Use the
pinned checkout and the notebook's Rust patches, rename the `#[pymodule]`
initialization function to `libriichi_sanma`, set `PYO3_PYTHON` to the target
CPython 3.11 interpreter, and build the crate with `cargo build --manifest-path
libriichi/Cargo.toml --locked --release --lib`. On Windows x64, copy the resulting `libriichi.dll`
to `runtime/libriichi_sanma/libriichi_sanma.pyd`. On Linux, copy
`liblibriichi.so` to `runtime/libriichi_sanma/libriichi_sanma.so`. A stable-ABI
build still needs to match the target operating system and CPU architecture.

### Run from source

Use Python 3.11, uv and a Rust toolchain for the official four-player extension.
The following PowerShell commands keep checkouts, archives and extracted runtime
files in local paths outside the Git index:

```powershell
uv run python scripts\setup_runtime.py --runtime-dir build --mortal-checkout C:\Java\Mortal --config-out adapter.toml
uv run --extra torch mchjong-mortal-adapter --config adapter.toml
```

Setup keeps existing configs and extracted runtimes. Use `--force` to replace
them. Start ONNX-only configurations with `uv run mchjong-mortal-adapter
--config adapter.toml`.

Or run the equivalent manual steps when preparing local checkouts outside Git:

```powershell
git clone https://github.com/Equim-chan/Mortal.git C:\Java\Mortal
git -C C:\Java\Mortal checkout 0cff2b52982be5b1163aa9a62fb01f03ce91e0d2
cargo build --manifest-path C:\Java\Mortal\libriichi\Cargo.toml --release --lib
New-Item -ItemType Directory -Force build\libriichi4
Copy-Item C:\Java\Mortal\target\release\riichi.dll build\libriichi4\libriichi.pyd
Invoke-WebRequest https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release4p.zip -OutFile build\release4p.zip
Invoke-WebRequest https://github.com/shinkuan/Akagi-MjaiBot-Mortal/releases/download/v0.1.0/release3p.zip -OutFile build\release3p.zip
Get-FileHash build\release4p.zip, build\release3p.zip -Algorithm SHA256
Expand-Archive build\release4p.zip build\akagi4
Expand-Archive build\release3p.zip build\akagi3
uv sync --python 3.11
uv run --extra torch mchjong-mortal-adapter --mortal-checkout C:\Java\Mortal --model-4p build\akagi4\mortal.pth --libriichi-4p-path build\libriichi4 --sanma-runtime build\akagi3
```

Compare both archive hashes with the table before extraction. For multi-bot
deployments or custom `mjai-subprocess` bots, start from
[adapter.example.toml](adapter.example.toml) and pass `--config`. The service
listens on `127.0.0.1:8791` by default; `--host`, `--port`, `--log-level`
(`debug`, `info`, `warning`, `error`) and `--auth-token` (or
`MCHJONG_ADAPTER_AUTH_TOKEN` / `server.auth_token`) override them. Use a nonempty
ASCII bearer token with no whitespace. When
`auth_token` is set, `/v1/bots` and `/v1/decisions` require
`Authorization: Bearer <token>` while `/v1/health` remains open. You can serve
four-player only (omit `--sanma-runtime`), three-player only (pass
`--sanma-runtime` alone), or multiple bots configured via TOML. Run one Uvicorn
worker so each model loads once and all seat sessions share it. On other
platforms, build the official `libriichi` extension for that Python interpreter
and place it under `--libriichi-4p-path`; the Akagi bundle selects its matching
`libriichi3p` binary for the current OS, architecture, and CPython version
from the runtime directory or its `libriichi/` subdirectory.

### External mjai subprocesses

`mjai-subprocess` starts one child per seat hand. It sends one JSON object per
stdin line and requires one flushed JSON object per line on stdout for each
event, including `{"type":"none"}` when there is no action. Use a wrapper for an
Akagi bot that expects arrays on stdin. Set `include_can_act = true` to attach
that flag to each input object. With `cwd` omitted, the child starts in the
directory containing `adapter.toml`. Bare executable names use normal PATH
lookup, and a relative executable path resolves from the child's `cwd`.

## HTTP contract

`GET /v1/health` returns
`{"protocol_version":1,"status":"ready","bots":2}` when both backends
have loaded (`bots` is 1 in four-player-only mode). `GET /v1/bots` returns
`protocol_version: 1` and Bot entries with stable `id`, display `name`,
`player_count`, and exact `presets`. The four-player model advertises
`mortal-4p` / `TENHOU_4`; the three-player model advertises
`mortal-3p` / `TENHOU_3`. `POST /v1/decisions` accepts one server-authorized
decision:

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

The response echoes `protocol_version`, `bot_id`, `table_id`, `session_id`, `hand_number`, `seat` and
`decision`, and returns `action_index` into the issued `legal_actions`. MChjong
authorizes the table and seat, supplies the legal list, and applies the index
only while the decision token remains current. Its current Bot Service client
consumes this response directly.

Tile IDs use MChjong's physical convention: `kind * 4 + copy`, with bit `256`
on a red five. `opening.hand` contains the acting seat's 13 tiles. The adapter
hides the other hands in mjai. `round` is the zero-based hand number across
winds. `events` is the complete chronological list since the opening. Each
request verifies the previous prefix and feeds new events to its bot. A delayed
dora that changes previously consumed mjai order triggers a fresh bot and full
replay. The final normalized event must offer the current decision. `session_id` identifies one
table runtime; session state is keyed by `(table_id, session_id, seat, bot_id)`. Each
session serializes its own requests while other sessions can infer concurrently.
Idle session state is removed after 30 minutes when the service receives a request.
Advance `hand_number` and send a new opening for each hand.

Event kinds are `DRAW`, `DISCARD`, `RIICHI_ACCEPTED`, `DORA`, `CHI`, `PON`,
`OPEN_KAN`, `CLOSED_KAN`, `ADDED_KAN` and `NUKI`. A draw supplies `seat` and
`tile`; a hidden opponent draw uses `tile: null`. A discard supplies `seat`,
`tile`, `tsumogiri` and `riichi`. Calls supply `seat`, `from_seat`,
`called_tile` and `tiles` consumed from the caller's hand. A closed kan supplies
all four tiles; an added kan supplies the added `tile` plus the original three
pon `tiles`; a north extraction supplies its `tile`. `DORA` supplies `tile`
only; any `DORA` events recorded immediately after a `DISCARD` (delayed open-kan
dora) are ordered ahead of `dahai` when feeding `libriichi` so the discard
remains the actionable final event. A reaction request supplies `focus` with the
claiming source seat and tile. `melds` lists the acting seat's existing pon
tiles when an added kan is legal. `drawn_tile` disambiguates an ordinary discard
from tsumogiri.

The adapter resolves Mortal's `reach` followed by `dahai` into one `RIICHI`
choice, matches call source and consumed tiles, and handles kan selection and
sanma north extraction. Identical physical copies with the same visible face
choose the first server-issued matching index. Invalid request data or an
unsupported preset returns `422`. An incompatible protocol version returns
`400`. A backend failure or invalid backend action returns `502`, an unavailable
backend returns `503`, and a subprocess timeout returns `504`. Child stderr
and local paths stay in server logs. A backend failure drops the session so the
next request can rebuild from the full history. Repeated identical requests
for the last decision return the cached answer.

## Verify

GitHub Actions uses Python 3.11, `uv sync --locked`, `uv run pytest -q` and
`uv build`. The fast suite uses test doubles. Run the
explicit real-model smoke after installing the inputs above:

```powershell
uv run --extra torch python smoke\real_models.py --mortal-checkout C:\Java\Mortal --model-4p build\akagi4\mortal.pth --libriichi-4p-path build\libriichi4 --sanma-runtime build\akagi3
```

The smoke loads both checkpoints and native extensions in one process, calls
`start_game` and `start_kyoku` through `/v1/decisions`, checks the returned
legal index for both player counts, then exercises four-player inference again
after three-player inference. It is separate from the default pytest suite.

The adapter is licensed under AGPL-3.0-or-later. External runtimes and model
exports carry their respective licenses.
