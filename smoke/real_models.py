"""Explicit HTTP smoke for external Mortal checkpoints and native extensions."""

import argparse
import importlib
import sys
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from mchjong_mortal_adapter.api import create_app
from mchjong_mortal_adapter.backends import FourPlayerBackend, ThreePlayerBackend
from mchjong_mortal_adapter.config import instantiate_bots, load_config
from mchjong_mortal_adapter.service import DecisionService


def position(players: int, *, bot_id: str | None = None, hand_number: int = 0) -> dict:
    hand = ([0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 112, 116, 120]
            if players == 4 else [0, 32, 36, 40, 48, 60, 72, 84, 88, 96, 108, 112, 116])
    drawn = 124 if players == 4 else 128
    return {
        "table_id": str(UUID(int=players)),
        "session_id": str(UUID(int=players + 10)),
        "hand_number": hand_number,
        "seat": 0,
        "protocol_version": 1,
        "bot_id": bot_id or ("mortal-4p" if players == 4 else "mortal-3p"),
        "preset": "TENHOU_4" if players == 4 else "TENHOU_3",
        "player_count": players,
        "decision": 1,
        "opening": {
            "round": hand_number % 4, "dealer": hand_number % players, "honba": 0, "riichi_sticks": 0,
            "scores": [25000 if players == 4 else 35000] * players,
            "hand": hand, "dora_marker": 132,
        },
        "events": [{"kind": "DRAW", "seat": 0, "tile": drawn}],
        "legal_actions": [{"type": "DISCARD", "tiles": [tile]} for tile in [*hand, drawn]],
        "drawn_tile": drawn,
        "focus": None,
        "melds": [],
    }


def _check_decision(client: TestClient, issued: dict) -> None:
    response = client.post("/v1/decisions", json=issued)
    if response.status_code != 200:
        raise AssertionError(
            f"{issued['player_count']}p decision failed (bot={issued['bot_id']}, hand={issued['hand_number']}): "
            f"{response.status_code} {response.text}"
        )
    answer = response.json()
    assert 0 <= answer["action_index"] < len(issued["legal_actions"])
    assert answer["session_id"] == issued["session_id"]
    assert answer["decision"] == issued["decision"]
    assert "action_id" not in answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mortal-checkout", type=Path)
    parser.add_argument("--model-4p", type=Path)
    parser.add_argument("--libriichi-4p-path", type=Path)
    parser.add_argument("--sanma-runtime", type=Path)
    args = parser.parse_args()

    if args.config is not None:
        cfg = load_config(args.config)
        service = DecisionService(
            instantiate_bots(cfg.bots),
            session_ttl_seconds=cfg.server.session_ttl_seconds,
        )
    else:
        if not (args.mortal_checkout and args.model_4p and args.libriichi_4p_path and args.sanma_runtime):
            parser.error("pass --config or all of --mortal-checkout, --model-4p, --libriichi-4p-path, --sanma-runtime")
        four = FourPlayerBackend(args.mortal_checkout, args.model_4p, args.libriichi_4p_path)
        four_module = importlib.import_module("libriichi")
        three = ThreePlayerBackend(args.sanma_runtime)
        assert importlib.import_module("libriichi") is four_module
        assert importlib.import_module("libriichi.consts").ACTION_SPACE == 46
        assert importlib.import_module("libriichi3p.consts").ACTION_SPACE == 44
        assert sys.modules["libriichi3p"] is not four_module
        service = DecisionService({four.name: (4, four), three.name: (3, three)})

    with TestClient(create_app(service)) as client:
        assert client.get("/v1/health").json() == {
            "protocol_version": 1, "status": "ready", "bots": len(service.bots),
        }
        listed = client.get("/v1/bots").json()["bots"]
        assert len(listed) == len(service.bots)
        for bot in listed:
            players = bot["player_count"]
            for hand_number in (0, 1):
                issued = position(players, bot_id=bot["id"], hand_number=hand_number)
                _check_decision(client, issued)
            print(f"{players}p real model ({bot['id']}): PASS across hand 0 -> 1")
        if "mortal-4p" in service.bots:
            four_again = position(4, bot_id="mortal-4p")
            four_again["session_id"] = str(UUID(int=44))
            _check_decision(client, four_again)
            print("same-process libriichi/libriichi3p isolation: PASS")


if __name__ == "__main__":
    main()
