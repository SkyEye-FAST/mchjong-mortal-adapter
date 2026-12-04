"""TOML configuration loader for standalone multi-bot adapter deployments."""

import math
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .backends import (
    DEFAULT_PRESETS,
    PRESETS_BY_PLAYERS,
    VALID_BOT_ID,
    FourPlayerBackend,
    MjaiSubprocessBackend,
    OnnxFourPlayerBackend,
    OnnxSanmaV5Backend,
    OnnxThreePlayerBackend,
    RegisteredBot,
    ThreePlayerBackend,
)

BotKind = Literal[
    "mortal-4p",
    "akagi-3p",
    "mortal-4p-onnx",
    "mortal-3p-onnx",
    "mortal-3p-v5-onnx",
    "mjai-subprocess",
]
LOG_LEVELS = frozenset({"debug", "info", "warning", "error"})
BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")


def validate_auth_token(token: object) -> str | None:
    if token is None:
        return None
    if not isinstance(token, str) or not BEARER_TOKEN.fullmatch(token):
        raise ValueError("auth_token must be a nonempty ASCII bearer token")
    return token


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8791
    log_level: str = "info"
    session_ttl_seconds: float = 30 * 60
    auth_token: str | None = None


@dataclass(frozen=True)
class BotEntry:
    id: str
    name: str
    kind: BotKind
    player_count: int
    presets: tuple[str, ...]
    mortal_checkout: Path | None = None
    model_path: Path | None = None
    libriichi_path: Path | None = None
    runtime_path: Path | None = None
    module_name: str = "libriichi_sanma"
    device: str = "cpu"
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 15.0
    include_can_act: bool = False


@dataclass(frozen=True)
class AdapterConfig:
    server: ServerConfig
    bots: tuple[BotEntry, ...]


def _resolve_path(base_dir: Path, raw: object, field_name: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty path string")
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def _parse_server(raw: object) -> ServerConfig:
    if raw is None:
        return ServerConfig()
    if not isinstance(raw, dict):
        raise ValueError("[server] must be a TOML table")
    host = raw.get("host", "127.0.0.1")
    if not isinstance(host, str) or not host.strip():
        raise ValueError("server.host must be a non-empty string")
    port = raw.get("port", 8791)
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError("server.port must be an integer between 1 and 65535")
    log_level = raw.get("log_level", "info")
    if not isinstance(log_level, str) or log_level not in LOG_LEVELS:
        raise ValueError(f"server.log_level must be one of {sorted(LOG_LEVELS)}")
    ttl = raw.get("session_ttl_seconds", 1800.0)
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("server.session_ttl_seconds must be finite and positive")
    token = validate_auth_token(raw.get("auth_token"))
    return ServerConfig(
        host=host,
        port=port,
        log_level=log_level,
        session_ttl_seconds=float(ttl),
        auth_token=token,
    )


def _parse_presets(raw_presets: object, player_count: int, bot_id: str) -> tuple[str, ...]:
    if raw_presets is None:
        return DEFAULT_PRESETS[player_count]
    if not isinstance(raw_presets, list) or not raw_presets or not all(isinstance(p, str) for p in raw_presets):
        raise ValueError(f"bots[{bot_id}].presets must be a non-empty list of strings")
    allowed = PRESETS_BY_PLAYERS[player_count]
    invalid = [preset for preset in raw_presets if preset not in allowed]
    if invalid:
        raise ValueError(f"bots[{bot_id}].presets contains unsupported values for {player_count}p: {invalid!r}")
    return tuple(raw_presets)


def _parse_bot(raw: object, base_dir: Path, seen_ids: set[str]) -> BotEntry:
    if not isinstance(raw, dict):
        raise ValueError("each [[bots]] entry must be a TOML table")
    bot_id = raw.get("id")
    if not isinstance(bot_id, str) or not VALID_BOT_ID.match(bot_id):
        raise ValueError(f"invalid bot id: {bot_id!r}")
    if bot_id in seen_ids:
        raise ValueError(f"duplicate bot id in config: {bot_id!r}")
    seen_ids.add(bot_id)

    name = raw.get("name", bot_id.replace("-", " ").title())
    if not isinstance(name, str) or not name.strip() or len(name) > 64:
        raise ValueError(f"bots[{bot_id}].name must be 1..64 non-blank characters")

    kind = raw.get("kind")
    if kind not in (
        "mortal-4p",
        "akagi-3p",
        "mortal-4p-onnx",
        "mortal-3p-onnx",
        "mortal-3p-v5-onnx",
        "mjai-subprocess",
    ):
        raise ValueError(
            f"bots[{bot_id}].kind must be 'mortal-4p', 'akagi-3p', 'mortal-4p-onnx', 'mortal-3p-onnx', 'mortal-3p-v5-onnx', or 'mjai-subprocess'"
        )

    if kind == "mortal-4p":
        player_count = raw.get("player_count", 4)
        if player_count != 4:
            raise ValueError(f"bots[{bot_id}] with kind 'mortal-4p' requires player_count = 4")
        presets = _parse_presets(raw.get("presets"), 4, bot_id)
        device = raw.get("device", "cpu")
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"bots[{bot_id}].device must be a non-empty string")
        return BotEntry(
            id=bot_id,
            name=name,
            kind="mortal-4p",
            player_count=4,
            presets=presets,
            mortal_checkout=_resolve_path(base_dir, raw.get("mortal_checkout"), f"bots[{bot_id}].mortal_checkout"),
            model_path=_resolve_path(base_dir, raw.get("model_path"), f"bots[{bot_id}].model_path"),
            libriichi_path=_resolve_path(base_dir, raw.get("libriichi_path"), f"bots[{bot_id}].libriichi_path"),
            device=device,
        )

    if kind == "akagi-3p":
        player_count = raw.get("player_count", 3)
        if player_count != 3:
            raise ValueError(f"bots[{bot_id}] with kind 'akagi-3p' requires player_count = 3")
        presets = _parse_presets(raw.get("presets"), 3, bot_id)
        device = raw.get("device", "cpu")
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"bots[{bot_id}].device must be a non-empty string")
        model_raw = raw.get("model_path")
        model_path = _resolve_path(base_dir, model_raw, f"bots[{bot_id}].model_path") if model_raw is not None else None
        return BotEntry(
            id=bot_id,
            name=name,
            kind="akagi-3p",
            player_count=3,
            presets=presets,
            runtime_path=_resolve_path(base_dir, raw.get("runtime_path"), f"bots[{bot_id}].runtime_path"),
            model_path=model_path,
            device=device,
        )

    if kind == "mortal-4p-onnx":
        player_count = raw.get("player_count", 4)
        if player_count != 4:
            raise ValueError(f"bots[{bot_id}] with kind 'mortal-4p-onnx' requires player_count = 4")
        presets = _parse_presets(raw.get("presets"), 4, bot_id)
        return BotEntry(
            id=bot_id,
            name=name,
            kind="mortal-4p-onnx",
            player_count=4,
            presets=presets,
            model_path=_resolve_path(base_dir, raw.get("model_path"), f"bots[{bot_id}].model_path"),
            libriichi_path=_resolve_path(base_dir, raw.get("libriichi_path"), f"bots[{bot_id}].libriichi_path"),
        )

    if kind == "mortal-3p-onnx":
        player_count = raw.get("player_count", 3)
        if player_count != 3:
            raise ValueError(f"bots[{bot_id}] with kind 'mortal-3p-onnx' requires player_count = 3")
        presets = _parse_presets(raw.get("presets"), 3, bot_id)
        lib_raw = raw.get("libriichi_path") if raw.get("libriichi_path") is not None else raw.get("runtime_path")
        return BotEntry(
            id=bot_id,
            name=name,
            kind="mortal-3p-onnx",
            player_count=3,
            presets=presets,
            model_path=_resolve_path(base_dir, raw.get("model_path"), f"bots[{bot_id}].model_path"),
            libriichi_path=_resolve_path(base_dir, lib_raw, f"bots[{bot_id}].libriichi_path"),
        )

    if kind == "mortal-3p-v5-onnx":
        player_count = raw.get("player_count", 3)
        if player_count != 3:
            raise ValueError(f"bots[{bot_id}] with kind 'mortal-3p-v5-onnx' requires player_count = 3")
        presets = _parse_presets(raw.get("presets"), 3, bot_id)
        lib_raw = raw.get("libriichi_path") if raw.get("libriichi_path") is not None else raw.get("runtime_path")
        module_name = raw.get("module_name", "libriichi_sanma")
        if not isinstance(module_name, str) or not module_name.strip():
            raise ValueError(f"bots[{bot_id}].module_name must be a non-empty string")
        return BotEntry(
            id=bot_id,
            name=name,
            kind="mortal-3p-v5-onnx",
            player_count=3,
            presets=presets,
            model_path=_resolve_path(base_dir, raw.get("model_path"), f"bots[{bot_id}].model_path"),
            libriichi_path=_resolve_path(base_dir, lib_raw, f"bots[{bot_id}].libriichi_path"),
            module_name=module_name.strip(),
        )

    player_count = raw.get("player_count")
    if isinstance(player_count, bool) or player_count not in (3, 4):
        raise ValueError(f"bots[{bot_id}] with kind 'mjai-subprocess' requires player_count = 3 or 4")
    presets = _parse_presets(raw.get("presets"), player_count, bot_id)
    command = raw.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(part, str) and part for part in command):
        raise ValueError(f"bots[{bot_id}].command must be a non-empty list of strings")
    cwd_raw = raw.get("cwd")
    cwd = _resolve_path(base_dir, cwd_raw, f"bots[{bot_id}].cwd") if cwd_raw is not None else base_dir
    env_raw = raw.get("env", {})
    if not isinstance(env_raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()):
        raise ValueError(f"bots[{bot_id}].env must be a table of string values")
    timeout = raw.get("timeout_seconds", 15.0)
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError(f"bots[{bot_id}].timeout_seconds must be finite and positive")
    include_can_act = raw.get("include_can_act", False)
    if not isinstance(include_can_act, bool):
        raise ValueError(f"bots[{bot_id}].include_can_act must be a boolean")
    return BotEntry(
        id=bot_id,
        name=name,
        kind="mjai-subprocess",
        player_count=player_count,
        presets=presets,
        command=tuple(command),
        cwd=cwd,
        env=dict(env_raw),
        timeout_seconds=float(timeout),
        include_can_act=include_can_act,
    )


def load_config(path: Path) -> AdapterConfig:
    resolved = path.resolve(strict=True)
    data = tomllib.loads(resolved.read_text(encoding="utf-8"))
    server = _parse_server(data.get("server"))
    raw_bots = data.get("bots")
    if not isinstance(raw_bots, list) or not raw_bots:
        raise ValueError("config must define at least one [[bots]] entry")
    seen_ids: set[str] = set()
    bots = tuple(_parse_bot(entry, resolved.parent, seen_ids) for entry in raw_bots)
    return AdapterConfig(server=server, bots=bots)


def instantiate_bots(entries: Sequence[BotEntry]) -> list[RegisteredBot]:
    registered: list[RegisteredBot] = []
    for entry in entries:
        if entry.kind == "mortal-4p":
            assert entry.mortal_checkout and entry.model_path and entry.libriichi_path
            backend = FourPlayerBackend(
                entry.mortal_checkout,
                entry.model_path,
                entry.libriichi_path,
                name=entry.id,
                device=entry.device,
            )
        elif entry.kind == "akagi-3p":
            assert entry.runtime_path
            backend = ThreePlayerBackend(
                entry.runtime_path,
                name=entry.id,
                model_path=entry.model_path,
                device=entry.device,
            )
        elif entry.kind == "mortal-4p-onnx":
            assert entry.model_path and entry.libriichi_path
            backend = OnnxFourPlayerBackend(
                entry.model_path,
                entry.libriichi_path,
                name=entry.id,
            )
        elif entry.kind == "mortal-3p-onnx":
            assert entry.model_path and entry.libriichi_path
            backend = OnnxThreePlayerBackend(
                entry.model_path,
                entry.libriichi_path,
                name=entry.id,
            )
        elif entry.kind == "mortal-3p-v5-onnx":
            assert entry.model_path and entry.libriichi_path
            backend = OnnxSanmaV5Backend(
                entry.model_path,
                entry.libriichi_path,
                name=entry.id,
                module_name=entry.module_name,
            )
        else:
            backend = MjaiSubprocessBackend(
                entry.id,
                entry.command,
                cwd=entry.cwd,
                env=entry.env,
                timeout_seconds=entry.timeout_seconds,
                include_can_act=entry.include_can_act,
            )
        registered.append(
            RegisteredBot(
                id=entry.id,
                name=entry.name,
                player_count=entry.player_count,
                presets=entry.presets,
                backend=backend,
            )
        )
    return registered
