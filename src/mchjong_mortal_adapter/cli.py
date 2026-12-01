"""Start one local process with one model instance per configured backend."""

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn

from .api import create_app
from .backends import BotBackend, FourPlayerBackend, ThreePlayerBackend
from .config import instantiate_bots, load_config, validate_auth_token
from .service import DecisionService

LOGGER = logging.getLogger(__name__)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def default_config_path() -> Path | None:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "adapter.toml")
    candidates.append(Path.cwd() / "adapter.toml")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MChjong Mortal local inference service")
    parser.add_argument("--config", type=Path, help="Path to a TOML adapter config file")
    parser.add_argument("--mortal-checkout", type=Path)
    parser.add_argument("--model-4p", type=Path)
    parser.add_argument("--libriichi-4p-path", type=Path)
    parser.add_argument("--sanma-runtime", type=Path)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default=None)
    parser.add_argument("--auth-token", default=None)
    args = parser.parse_args(argv)

    four_args = (args.mortal_checkout, args.model_4p, args.libriichi_4p_path)
    if args.config is not None:
        if any(four_args) or args.sanma_runtime is not None:
            parser.error("--config cannot be combined with --mortal-checkout, --model-4p, --libriichi-4p-path, or --sanma-runtime")
        return args

    if not any(four_args) and args.sanma_runtime is None:
        discovered = default_config_path()
        if discovered is not None:
            args.config = discovered
            return args
        parser.error(
            "at least one backend must be configured (--config, adjacent adapter.toml, 4p arguments, or --sanma-runtime)"
        )

    args.host = args.host or "127.0.0.1"
    args.port = 8791 if args.port is None else args.port
    args.log_level = args.log_level or "info"
    if any(four_args) and not all(four_args):
        parser.error("--mortal-checkout, --model-4p, and --libriichi-4p-path must be provided together")
    return args


def main() -> None:
    args = parse_args()
    try:
        cli_token = validate_auth_token(args.auth_token)
        env_token = validate_auth_token(os.environ.get("MCHJONG_ADAPTER_AUTH_TOKEN"))
        config = load_config(args.config) if args.config is not None else None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if config is not None:
        host = args.host or config.server.host
        port = args.port if args.port is not None else config.server.port
        log_level = args.log_level or config.server.log_level
        auth_token = cli_token or config.server.auth_token or env_token
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        service = DecisionService(
            instantiate_bots(config.bots),
            session_ttl_seconds=config.server.session_ttl_seconds,
        )
    else:
        host = args.host
        port = args.port
        log_level = args.log_level
        auth_token = cli_token or env_token
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        backends: dict[str, tuple[int, BotBackend]] = {}
        if args.mortal_checkout is not None:
            four = FourPlayerBackend(args.mortal_checkout, args.model_4p, args.libriichi_4p_path)
            backends[four.name] = (4, four)
        if args.sanma_runtime is not None:
            three = ThreePlayerBackend(args.sanma_runtime)
            backends[three.name] = (3, three)
        service = DecisionService(backends)

    if host not in LOOPBACK_HOSTS and auth_token is None:
        LOGGER.warning("Binding non-loopback host %s without auth_token; configure auth_token for remote access", host)
    LOGGER.info(
        "Starting MChjong Mortal adapter on %s:%s with bots=%s auth=%s",
        host, port, sorted(service.bots), "enabled" if auth_token else "disabled",
    )
    uvicorn.run(
        create_app(service, auth_token=auth_token),
        host=host,
        port=port,
        workers=1,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
