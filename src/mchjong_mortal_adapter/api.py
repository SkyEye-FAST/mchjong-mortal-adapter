"""Small loopback HTTP API for MChjong's server-owned decisions."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .contracts import PROTOCOL_VERSION, DecisionRequest, DecisionResponse
from .service import DecisionError, DecisionService


def create_app(service: DecisionService) -> FastAPI:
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

    @app.get("/v1/bots")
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

    @app.post("/v1/decisions", response_model=DecisionResponse)
    def decide(request: DecisionRequest) -> DecisionResponse:
        try:
            return service.decide(request)
        except DecisionError as error:
            raise HTTPException(error.status, error.detail) from error

    return app
