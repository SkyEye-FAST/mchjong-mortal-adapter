import sys
from collections import deque
from uuid import UUID

from fastapi.testclient import TestClient

from mchjong_mortal_adapter.api import create_app
from mchjong_mortal_adapter.backends import MjaiSubprocessBackend, RegisteredBot
from mchjong_mortal_adapter.contracts import PROTOCOL_VERSION
from mchjong_mortal_adapter.service import DecisionService


class _RecordingBackend:
    def __init__(self, name: str, replies: list[dict]):
        self.name = name
        self.replies = deque(replies)
        self.bots: list[dict] = []

    def new_bot(self, seat: int) -> dict:
        bot = {"seat": seat, "events": []}
        self.bots.append(bot)
        return bot

    def react(self, bot: dict, event: dict, can_act: bool) -> dict | None:
        bot["events"].append((event, can_act))
        return self.replies.popleft() if can_act else None

    def resolve_reach(self, bot: dict, response: dict, seat: int) -> tuple[dict, bool]:
        bot["events"].append(({"type": "reach", "actor": seat}, True))
        return self.replies.popleft(), True


def _payload(
    *,
    bot_id: str,
    players: int,
    hand_number: int,
    decision: int,
    events: list[dict],
    legal_actions: list[dict],
    seat: int = 0,
    focus: dict | None = None,
    drawn_tile: int | None = None,
    melds: list[dict] | None = None,
) -> dict:
    hand4 = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 52, 53 | 256]
    hand3 = [0, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 120]
    return {
        "protocol_version": PROTOCOL_VERSION,
        "bot_id": bot_id,
        "preset": "TENHOU_3" if players == 3 else "TENHOU_4",
        "table_id": str(UUID(int=100)),
        "session_id": str(UUID(int=200 + players)),
        "hand_number": hand_number,
        "seat": seat,
        "player_count": players,
        "decision": decision,
        "opening": {
            "round": hand_number,
            "dealer": hand_number % players,
            "honba": 0,
            "riichi_sticks": 0,
            "scores": [25000 if players == 4 else 35000] * players,
            "hand": hand4 if players == 4 else hand3,
            "dora_marker": 108,
        },
        "events": events,
        "legal_actions": legal_actions,
        "focus": focus,
        "drawn_tile": drawn_tile,
        "melds": melds or [],
    }


def _post_ok(client: TestClient, body: dict) -> int:
    response = client.post("/v1/decisions", json=body)
    assert response.status_code == 200, response.text
    return response.json()["action_index"]


def test_full_4p_chi_pon_added_kan_ron_and_next_hand_lifecycle():
    backend = _RecordingBackend(
        "mortal-4p",
        [
            {"type": "chi", "actor": 0, "target": 3, "pai": "3m", "consumed": ["1m", "2m"]},
            {"type": "dahai", "actor": 0, "pai": "4m", "tsumogiri": False},
            {"type": "pon", "actor": 0, "target": 2, "pai": "5p", "consumed": ["5pr", "5p"]},
            {"type": "kakan", "actor": 0, "pai": "5p", "consumed": ["5p", "5p", "5pr"]},
            {"type": "hora", "actor": 0, "target": 1},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        ],
    )
    client = TestClient(create_app(DecisionService({"mortal-4p": (4, backend)})))

    # 1) Opponent discards 3m -> seat 0 chooses CHI [0, 4]
    events = [{"kind": "DISCARD", "seat": 3, "tile": 8}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=1,
            events=events,
            focus={"seat": 3, "tile": 8},
            legal_actions=[{"type": "PASS"}, {"type": "CHI", "tiles": [0, 4]}],
        ),
    ) == 1

    # 2) CHI resolves -> seat 0 discards 4m (tile 12)
    events = [*events, {"kind": "CHI", "seat": 0, "from_seat": 3, "called_tile": 8, "tiles": [0, 4]}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=2,
            events=events,
            legal_actions=[{"type": "DISCARD", "tiles": [12]}, {"type": "DISCARD", "tiles": [16]}],
        ),
    ) == 0

    # 3) Opponent 2 discards 5p (tile 54) -> seat 0 chooses PON [53|256, 55] (red + non-red)
    events = [
        *events,
        {"kind": "DISCARD", "seat": 0, "tile": 12},
        {"kind": "DRAW", "seat": 1, "tile": None},
        {"kind": "DISCARD", "seat": 1, "tile": 60},
        {"kind": "DRAW", "seat": 2, "tile": None},
        {"kind": "DISCARD", "seat": 2, "tile": 54},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=3,
            events=events,
            focus={"seat": 2, "tile": 54},
            legal_actions=[
                {"type": "PASS"},
                {"type": "PON", "tiles": [52, 55]},
                {"type": "PON", "tiles": [53 | 256, 55]},
            ],
        ),
    ) == 2

    # 4) PON resolves, seat 0 later draws 4th 5p (tile 52) -> ADDED_KAN
    events = [
        *events,
        {"kind": "PON", "seat": 0, "from_seat": 2, "called_tile": 54, "tiles": [53 | 256, 55]},
        {"kind": "DISCARD", "seat": 0, "tile": 16},
        {"kind": "DRAW", "seat": 1, "tile": None},
        {"kind": "DISCARD", "seat": 1, "tile": 64},
        {"kind": "DRAW", "seat": 0, "tile": 52},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=4,
            events=events,
            drawn_tile=52,
            melds=[{"kind": "PON", "tiles": [53 | 256, 54, 55]}],
            legal_actions=[{"type": "DISCARD", "tiles": [52]}, {"type": "ADDED_KAN", "tiles": [52]}],
        ),
    ) == 1

    # 5) Later opponent 1 declares ADDED_KAN -> seat 0 claims chankan RON
    events = [
        *events,
        {"kind": "ADDED_KAN", "seat": 0, "tile": 52, "tiles": [53 | 256, 54, 55]},
        {"kind": "DRAW", "seat": 0, "tile": 72},
        {"kind": "DORA", "tile": 112},
        {"kind": "DISCARD", "seat": 0, "tile": 72, "tsumogiri": True},
        {"kind": "DRAW", "seat": 1, "tile": None},
        {"kind": "ADDED_KAN", "seat": 1, "tile": 88, "tiles": [89, 90, 91]},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=5,
            events=events,
            focus={"seat": 1, "tile": 88},
            legal_actions=[{"type": "PASS"}, {"type": "RON"}],
        ),
    ) == 1

    # 6) Advance to hand_number=1 -> fresh bot created with new opening
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=1,
            decision=1,
            events=[{"kind": "DRAW", "seat": 0, "tile": 52}],
            drawn_tile=52,
            legal_actions=[{"type": "DISCARD", "tiles": [0]}],
        ),
    ) == 0

    assert len(backend.bots) == 2
    assert [ev["type"] for ev, _ in backend.bots[1]["events"]] == ["start_game", "start_kyoku", "tsumo"]


def test_full_4p_open_kan_delayed_dora_riichi_and_tsumo():
    backend = _RecordingBackend(
        "mortal-4p",
        [
            {"type": "daiminkan", "actor": 0, "target": 1, "pai": "6p", "consumed": ["6p", "6p", "6p"]},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
            {"type": "none"},
            {"type": "hora", "actor": 0, "target": 0},
        ],
    )
    client = TestClient(create_app(DecisionService({"mortal-4p": (4, backend)})))

    events = [{"kind": "DISCARD", "seat": 1, "tile": 56}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=1,
            events=events,
            focus={"seat": 1, "tile": 56},
            legal_actions=[{"type": "PASS"}, {"type": "OPEN_KAN", "tiles": [57, 58, 59]}],
        ),
    ) == 1

    # OPEN_KAN -> replacement DRAW -> seat 0 declares RIICHI
    events = [
        *events,
        {"kind": "OPEN_KAN", "seat": 0, "from_seat": 1, "called_tile": 56, "tiles": [57, 58, 59]},
        {"kind": "DRAW", "seat": 0, "tile": 80},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=2,
            events=events,
            drawn_tile=80,
            legal_actions=[{"type": "DISCARD", "tiles": [0]}, {"type": "RIICHI", "tiles": [0]}],
        ),
    ) == 1

    # RIICHI discard + delayed kan DORA + RIICHI_ACCEPTED + opponent discard + DORA
    events = [
        *events,
        {"kind": "DISCARD", "seat": 0, "tile": 0, "riichi": True},
        {"kind": "DORA", "tile": 112},
        {"kind": "RIICHI_ACCEPTED", "seat": 0},
        {"kind": "DRAW", "seat": 1, "tile": None},
        {"kind": "DISCARD", "seat": 1, "tile": 84},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=3,
            events=events,
            focus={"seat": 1, "tile": 84},
            legal_actions=[{"type": "PASS"}],
        ),
    ) == 0

    # Next self-draw -> TSUMO
    events = [*events, {"kind": "DRAW", "seat": 0, "tile": 92}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=4,
            events=events,
            drawn_tile=92,
            legal_actions=[{"type": "DISCARD", "tiles": [92]}, {"type": "TSUMO"}],
        ),
    ) == 1


def test_full_4p_closed_kan_and_abort_nine():
    backend = _RecordingBackend(
        "mortal-4p",
        [
            {"type": "ankan", "actor": 0, "consumed": ["1m", "1m", "1m", "1m"]},
            {"type": "ryukyoku", "actor": 0},
        ],
    )
    client = TestClient(create_app(DecisionService({"mortal-4p": (4, backend)})))

    events = [{"kind": "DRAW", "seat": 0, "tile": 3}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=1,
            events=events,
            drawn_tile=3,
            legal_actions=[{"type": "DISCARD", "tiles": [3]}, {"type": "CLOSED_KAN", "tiles": [0, 1, 2, 3]}],
        ),
    ) == 1

    events = [
        *events,
        {"kind": "CLOSED_KAN", "seat": 0, "tiles": [0, 1, 2, 3]},
        {"kind": "DORA", "tile": 116},
        {"kind": "DRAW", "seat": 0, "tile": 120},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-4p",
            players=4,
            hand_number=0,
            decision=2,
            events=events,
            drawn_tile=120,
            legal_actions=[{"type": "DISCARD", "tiles": [120]}, {"type": "ABORT_NINE"}],
        ),
    ) == 1


def test_full_3p_adapter_nuki_robbing_north_and_multi_hand_with_scripted_backend():
    # Scripted hora verifies the HTTP mapping. Native move generation is controlled by libriichi.
    backend = _RecordingBackend(
        "mortal-3p",
        [
            {"type": "kita", "actor": 0},
            {"type": "hora", "actor": 0, "target": 1},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        ],
    )
    client = TestClient(create_app(DecisionService({"mortal-3p": (3, backend)})))

    events = [{"kind": "DRAW", "seat": 0, "tile": 80}]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-3p",
            players=3,
            hand_number=0,
            decision=1,
            events=events,
            drawn_tile=80,
            legal_actions=[{"type": "DISCARD", "tiles": [80]}, {"type": "NUKI", "tiles": [120]}],
        ),
    ) == 1

    events = [
        *events,
        {"kind": "NUKI", "seat": 0, "tile": 120},
        {"kind": "DRAW", "seat": 0, "tile": 84},
        {"kind": "DISCARD", "seat": 0, "tile": 84, "tsumogiri": True},
        {"kind": "DRAW", "seat": 1, "tile": None},
        {"kind": "NUKI", "seat": 1, "tile": 121},
    ]
    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-3p",
            players=3,
            hand_number=0,
            decision=2,
            events=events,
            focus={"seat": 1, "tile": 121},
            legal_actions=[{"type": "PASS"}, {"type": "RON"}],
        ),
    ) == 1

    assert _post_ok(
        client,
        _payload(
            bot_id="mortal-3p",
            players=3,
            hand_number=1,
            decision=1,
            events=[{"kind": "DRAW", "seat": 0, "tile": 80}],
            drawn_tile=80,
            legal_actions=[{"type": "DISCARD", "tiles": [0]}],
        ),
    ) == 0


def test_app_lifespan_closes_subprocess_bots_on_shutdown():
    script = (
        "import json, sys\n"
        "for raw in sys.stdin:\n"
        "    ev = json.loads(raw)\n"
        "    out = {'type': 'none'} if ev['type'] != 'tsumo' else {'type': 'dahai', 'actor': 0, 'pai': '1m', 'tsumogiri': False}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    backend = MjaiSubprocessBackend("sub-4p", [sys.executable, "-c", script], timeout_seconds=3.0)
    service = DecisionService([
        RegisteredBot(id="sub-4p", name="Sub 4P", player_count=4, presets=("TENHOU_4",), backend=backend)
    ])
    app = create_app(service)
    proc = None
    with TestClient(app) as client:
        assert _post_ok(
            client,
            _payload(
                bot_id="sub-4p",
                players=4,
                hand_number=0,
                decision=1,
                events=[{"kind": "DRAW", "seat": 0, "tile": 52}],
                drawn_tile=52,
                legal_actions=[{"type": "DISCARD", "tiles": [0]}],
            ),
        ) == 0
        proc = next(iter(service.sessions.values())).bot.proc
        assert proc.poll() is None
    assert proc is not None and proc.poll() is not None
