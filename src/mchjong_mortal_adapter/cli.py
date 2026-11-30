"""Start one local process with one model instance per configured backend."""

import argparse
import logging
from pathlib import Path

import uvicorn

from .api import create_app
from .backends import BotBackend, FourPlayerBackend, ThreePlayerBackend
from .service import DecisionService

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MChjong Mortal local inference service")
    parser.add_argument("--mortal-checkout", type=Path)
    parser.add_argument("--model-4p", type=Path)
    parser.add_argument("--libriichi-4p-path", type=Path)
    parser.add_argument("--sanma-runtime", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default="info")
    args = parser.parse_args(argv)

    four_args = (args.mortal_checkout, args.model_4p, args.libriichi_4p_path)
    if any(four_args) and not all(four_args):
        parser.error("--mortal-checkout, --model-4p, and --libriichi-4p-path must be provided together")
    if not any(four_args) and args.sanma_runtime is None:
        parser.error("at least one backend must be configured (4p arguments or --sanma-runtime)")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    backends: dict[str, tuple[int, BotBackend]] = {}
    if args.mortal_checkout is not None:
        four = FourPlayerBackend(args.mortal_checkout, args.model_4p, args.libriichi_4p_path)
        backends[four.name] = (4, four)
    if args.sanma_runtime is not None:
        three = ThreePlayerBackend(args.sanma_runtime)
        backends[three.name] = (3, three)

    LOGGER.info("Starting MChjong Mortal adapter on %s:%s with bots=%s",
                args.host, args.port, sorted(backends))
    uvicorn.run(
        create_app(DecisionService(backends)),
        host=args.host,
        port=args.port,
        workers=1,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
