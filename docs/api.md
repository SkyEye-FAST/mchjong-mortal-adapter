# HTTP API & Subprocess Protocol

## HTTP Endpoints

- `GET /v1/health`: returns `{"protocol_version": 1, "status": "ready", "bots": <count>}` (always unauthenticated).
- `GET /v1/bots`: returns registered bot entries with `id`, `name`, `player_count`, and allowed `presets` (`TENHOU_4` / `TENHOU_3`).
- `POST /v1/decisions`: evaluates one decision step and returns `{"protocol_version": 1, "bot_id": ..., "table_id": ..., "session_id": ..., "hand_number": ..., "seat": ..., "decision": ..., "action_index": <int>}`.

When `server.auth_token` (or `--auth-token` / `MCHJONG_ADAPTER_AUTH_TOKEN`) is set, `/v1/bots` and `/v1/decisions` require `Authorization: Bearer <token>`.

## Decision Request Payload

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

## Protocol Semantics

- **Tile IDs**: physical tile IDs follow `kind * 4 + copy`, with bit `256` set on red fives.
- **Event kinds**: `DRAW`, `DISCARD`, `RIICHI_ACCEPTED`, `DORA`, `CHI`, `PON`, `OPEN_KAN`, `CLOSED_KAN`, `ADDED_KAN`, and `NUKI`.
- **Delayed open-kan dora**: `DORA` events recorded immediately after a `DISCARD` are normalized ahead of `dahai` so the discard remains the actionable final event.
- **Session state**: keyed by `(table_id, session_id, seat, bot_id)`. Each request verifies previously seen prefixes and replays incrementally, resetting cleanly if a hand changes or delayed dora alters event order. Idle sessions expire after `session_ttl_seconds` (default 1800s). Repeated identical requests for the last decision return the cached answer.
- **Error status codes**:
  - `400`: incompatible `protocol_version`
  - `401`: missing or invalid Bearer token
  - `422`: invalid request payload, unknown `bot_id`, or unsupported `preset`
  - `502`: backend failure or unmappable action
  - `503`: backend unavailable or disabled
  - `504`: external subprocess timeout

## External MJAI Subprocess (`mjai-subprocess`)

Configure a custom bot with `kind = "mjai-subprocess"` in `adapter.toml`:

- Spawns one child process per `(table_id, session_id, seat, bot_id)` hand.
- Writes one JSON object per stdin line and expects one flushed JSON response object per line on stdout (including `{"type":"none"}` when declining an action).
- Optional settings: `cwd` (defaults to the directory containing `adapter.toml`), `timeout_seconds`, and `include_can_act = true` to attach `can_act` flags to each input event.
