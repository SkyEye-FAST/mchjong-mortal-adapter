# HTTP API

The adapter exposes a stateful HTTP API so game servers can request bot actions from loaded engines or external CLI subprocesses without embedding Python or ML runtimes directly.

## HTTP Endpoints

- **`GET /v1/health`**: returns `{"protocol_version": 1, "status": "ready", "bots": <count>}` once all backends have loaded (stays open even when Bearer auth is enabled).
- **`GET /v1/bots`**: lists registered bots (`id`, `name`, `player_count`, `presets`).
- **`POST /v1/decisions`**: advances or replays a seat session and returns `action_index` pointing into the supplied `legal_actions` list.

When `server.auth_token` (or `--auth-token` / `MCHJONG_ADAPTER_AUTH_TOKEN`) is configured, `/v1/bots` and `/v1/decisions` require `Authorization: Bearer <token>`.

## Decision Request Example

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

## Protocol and Session Semantics

- **Tile IDs and events**: physical tiles follow `kind * 4 + copy` (bit `256` for red fives); events support `DRAW`, `DISCARD`, `RIICHI_ACCEPTED`, `DORA`, `CHI`, `PON`, `OPEN_KAN`, `CLOSED_KAN`, `ADDED_KAN`, and `NUKI`. Delayed open-kan `DORA` events recorded after a `DISCARD` are placed ahead of `dahai` so the discard stays actionable.
- **Session lifecycle**: state is keyed by `(table_id, session_id, seat, bot_id)`. Prefix mismatches or hand changes trigger a clean replay from `opening`, identical repeat calls return the cached index, and idle sessions expire after `session_ttl_seconds` (default 1800s).
- **Status codes**: `400` incompatible protocol version, `401` invalid Bearer token, `422` invalid request/preset, `502` backend error (resets that seat session), `503` backend unavailable, `504` subprocess timeout.

## External MJAI Subprocess (`mjai-subprocess`)

With `kind = "mjai-subprocess"`, each hand spawns a child process that reads one JSON event per stdin line and flushes one JSON response per stdout line (`{"type":"none"}` to pass). Omitting `cwd` runs the child in `adapter.toml`'s directory; `timeout_seconds` bounds response latency and `include_can_act = true` attaches `can_act` flags to incoming events.
