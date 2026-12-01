"""Small loopback HTTP API for MChjong's server-owned decisions."""

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException

from .config import BEARER_TOKEN, validate_auth_token
from .contracts import PROTOCOL_VERSION, DecisionRequest, DecisionResponse
from .service import DecisionError, DecisionService


def create_app(service: DecisionService, *, auth_token: str | None = None) -> FastAPI:
    expected_token = validate_auth_token(auth_token)

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if expected_token is None:
            return
        scheme, _, token = (authorization or "").partition(" ")
        if (scheme.lower() != "bearer" or not BEARER_TOKEN.fullmatch(token)
                or not hmac.compare_digest(token, expected_token)):
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="MChjong Mortal Adapter", version="0.1.0", lifespan=lifespan)

    @app.get("/v1/health")
    def health() -> dict:
        return {"protocol_version": PROTOCOL_VERSION, "status": "ready", "bots": len(service.bots)}

    @app.get("/v1/bots", dependencies=[Depends(require_auth)])
    def bots() -> dict:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "bots": [
                {
                    "id": bot.id,
                    "name": bot.name,
                    "player_count": bot.player_count,
                    "presets": list(bot.presets),
                }
                for _, bot in sorted(service.bots.items())
            ],
        }

    @app.post("/v1/decisions", response_model=DecisionResponse, dependencies=[Depends(require_auth)])
    def decide(request: DecisionRequest) -> DecisionResponse:
        try:
            return service.decide(request)
        except DecisionError as error:
            raise HTTPException(error.status, error.detail) from error

    return app
