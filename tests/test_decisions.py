import logging
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import ModuleType, SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from mchjong_mortal_adapter import UPSTREAM_REVISION
from mchjong_mortal_adapter.api import create_app
from mchjong_mortal_adapter.backends import (
    FourPlayerBackend,
    MjaiSubprocessBackend,
    RegisteredBot,
    ThreePlayerBackend,
    _revision,
)
from mchjong_mortal_adapter.cli import parse_args
from mchjong_mortal_adapter.contracts import PROTOCOL_VERSION, DecisionRequest
from mchjong_mortal_adapter.mjai import face, match_action
from mchjong_mortal_adapter.sanma_protocol import from_libriichi3p, to_libriichi3p
from mchjong_mortal_adapter.service import DecisionError, DecisionService


TABLE = UUID("00000000-0000-0000-0000-000000000001")
SESSION = UUID("00000000-0000-0000-0000-000000000011")


def request(*, table=TABLE, session=SESSION, hand=0, seat=0, players=4, bot_id="fake", decision=1, events=None,
            actions=None, focus=None, drawn=None, melds=None):
    drawn = (52 if players == 4 else 80) if drawn is None else drawn
    opening_hand = list(range(0, 52, 4)) if players == 4 else [
        0, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76,
    ]
    return DecisionRequest.model_validate({
        "table_id": str(table), "session_id": str(session), "hand_number": hand, "seat": seat,
        "protocol_version": PROTOCOL_VERSION, "bot_id": bot_id,
        "preset": "TENHOU_3" if players == 3 else "TENHOU_4",
        "player_count": players, "decision": decision,
        "opening": {"round": 0, "dealer": 0, "honba": 0, "riichi_sticks": 0,
                    "scores": [25000 if players == 4 else 35000] * players,
                    "hand": opening_hand,
                    "dora_marker": 108},
        "events": events if events is not None else [{"kind": "DRAW", "seat": seat, "tile": 52}],
        "legal_actions": actions if actions is not None else [{"type": "DISCARD", "tiles": [0]}],
        "focus": focus, "drawn_tile": drawn, "melds": melds or [],
    })


class FakeBackend:
    name = "fake"

    def __init__(self, replies):
        self.replies = deque(replies)
        self.bots = []

    def new_bot(self, seat):
        bot = {"seat": seat, "events": []}
        self.bots.append(bot)
        return bot

    def react(self, bot, event, can_act):
        bot["events"].append((event, can_act))
        return self.replies.popleft() if can_act else None

    def resolve_reach(self, bot, response, seat):
        bot["events"].append(({"type": "reach", "actor": seat}, True))
        return self.replies.popleft(), True


def test_model_loaded_once_for_multiple_seats(monkeypatch, tmp_path):
    checkout = tmp_path / "upstream"
    (checkout / "mortal").mkdir(parents=True)
    model_path = tmp_path / "weights.pth"
    model_path.touch()
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: SimpleNamespace(stdout=UPSTREAM_REVISION + "\n"))
    loads = []
    torch = ModuleType("torch")
    torch.set_num_threads = lambda _: None
    torch.load = lambda *args, **kwargs: (loads.append((args, kwargs)) or {
        "config": {"control": {"version": 4}, "resnet": {"conv_channels": 4, "num_blocks": 1}},
        "mortal": {}, "current_dqn": {},
    })
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Network:
        def __init__(self, **kwargs):
            pass

        def eval(self):
            return self

        def load_state_dict(self, state):
            pass

    model = ModuleType("model")
    model.Brain = Network
    model.DQN = Network
    engine = ModuleType("engine")
    engine.MortalEngine = lambda *args, **kwargs: object()
    bot_module = ModuleType("libriichi.mjai")
    bot_module.Bot = lambda engine, seat: (engine, seat)
    consts = ModuleType("libriichi.consts")
    consts.ACTION_SPACE = 46
    extension = ModuleType("libriichi")
    extension.__file__ = str(checkout / "mortal" / "libriichi.pyd")
    monkeypatch.setitem(sys.modules, "model", model)
    monkeypatch.setitem(sys.modules, "engine", engine)
    monkeypatch.setitem(sys.modules, "libriichi", extension)
    monkeypatch.setitem(sys.modules, "libriichi.mjai", bot_module)
    monkeypatch.setitem(sys.modules, "libriichi.consts", consts)
    monkeypatch.setattr("mchjong_mortal_adapter.backends._source_module",
                        lambda _, path: model if path.name == "model.py" else engine)

    backend = FourPlayerBackend(checkout, model_path, checkout / "mortal")
    first, second = backend.new_bot(0), backend.new_bot(1)
    assert first[0] is second[0] is backend.engine
    assert len(loads) == 1
    assert loads[0][1]["weights_only"] is True


def test_model_source_revision_is_strict(monkeypatch, tmp_path):
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: SimpleNamespace(stdout="wrong\n"))
    with pytest.raises(ValueError, match="unsupported official Mortal revision"):
        _revision(tmp_path, UPSTREAM_REVISION, "official Mortal")


def test_sanma_model_loaded_once_for_multiple_seats(monkeypatch, tmp_path):
    runtime = tmp_path / "sanma"
    runtime.mkdir()
    (runtime / "model.py").touch()
    (runtime / "mortal.pth").touch()
    loads = []
    torch = ModuleType("torch")
    torch.set_num_threads = lambda _: None
    torch.load = lambda *args, **kwargs: (loads.append(kwargs) or {
        "config": {"control": {"version": 4}, "resnet": {"conv_channels": 4, "num_blocks": 1}},
        "mortal": {}, "current_dqn": {},
    })
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Network:
        def __init__(self, **kwargs):
            pass

        def eval(self):
            return self

        def load_state_dict(self, state):
            pass

    model = SimpleNamespace(Brain=Network, DQN=Network, MortalEngine=lambda *args, **kwargs: object(),
                            Bot=lambda engine, seat: (engine, seat), ot_settings={})
    monkeypatch.setattr("mchjong_mortal_adapter.backends._source_module",
                        lambda _, path: model)
    extension = ModuleType("libriichi3p")
    extension.__file__ = str(runtime / "libriichi3p.pyd")
    consts = ModuleType("libriichi3p.consts")
    consts.ACTION_SPACE = 44
    consts.obs_shape = lambda version: (775, 34)
    monkeypatch.setitem(sys.modules, "libriichi3p", extension)
    monkeypatch.setitem(sys.modules, "libriichi3p.consts", consts)

    backend = ThreePlayerBackend(runtime)
    first, second = backend.new_bot(0), backend.new_bot(1)
    assert first[0] is second[0] is backend.engine
    assert len(loads) == 1 and loads[0]["weights_only"] is True
    assert model.ot_settings["online"] is False


def test_plain_decision_and_http_endpoints():
    backend = FakeBackend([{"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}])
    client = TestClient(create_app(DecisionService({backend.name: (4, backend)})))
    assert client.get("/v1/health").json() == {"protocol_version": PROTOCOL_VERSION, "status": "ready", "bots": 1}
    assert client.get("/v1/bots").json() == {"protocol_version": PROTOCOL_VERSION,
        "bots": [{"id": "fake", "name": "Fake", "player_count": 4,
                  "presets": ["TENHOU_4", "MAHJONG_SOUL_4"]}]}
    body = request().model_dump(mode="json")
    response = client.post("/v1/decisions", json=body)
    assert response.status_code == 200
    assert response.json()["action_index"] == 0
    assert response.json()["protocol_version"] == PROTOCOL_VERSION
    assert "action_id" not in response.json()
    assert client.post("/v1/decisions", json=body).json() == response.json()
    assert len(backend.bots) == 1


def test_bot_selection_protocol_and_preset_are_enforced():
    service = DecisionService({"fake": (4, FakeBackend([{"type": "none"}]))})
    client = TestClient(create_app(service))
    body = request(actions=[{"type": "PASS"}],
                   events=[{"kind": "DISCARD", "seat": 1, "tile": 0}]).model_dump(mode="json")
    for change, status in (({"bot_id": "other"}, 503),
                           ({"protocol_version": 2}, 400),
                           ({"preset": "MAHJONG_SOUL_3"}, 422)):
        assert client.post("/v1/decisions", json={**body, **change}).status_code == status
    assert service.sessions == {}


def test_bot_id_selects_between_backends_with_the_same_player_count():
    class OtherBackend(FakeBackend):
        name = "other"

    first = FakeBackend([{"type": "none"}])
    second = OtherBackend([{"type": "none"}])
    service = DecisionService({"fake": (4, first), "other": (4, second)})
    issued = request(bot_id="other", actions=[{"type": "PASS"}],
                     events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
    assert service.decide(issued).bot_id == "other"
    assert len(first.bots) == 0 and len(second.bots) == 1
    assert service.decide(request(actions=[{"type": "PASS"}],
                                  events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])).bot_id == "fake"
    assert len(first.bots) == 1


def test_idle_sessions_are_removed_before_new_decisions():
    backend = FakeBackend([{"type": "none"}, {"type": "none"}])
    service = DecisionService({backend.name: (4, backend)})
    first = request(actions=[{"type": "PASS"}], events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
    service.decide(first)
    key = first.table_id, first.session_id, first.seat, first.bot_id
    service.sessions[key].last_used -= service.SESSION_TTL_SECONDS + 1
    service.decide(request(table=UUID("00000000-0000-0000-0000-000000000002"),
                           actions=[{"type": "PASS"}], events=[{"kind": "DISCARD", "seat": 1, "tile": 0}]))
    assert key not in service.sessions


def test_reach_discard_and_echo_are_one_server_action():
    backend = FakeBackend([
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": False},
    ])
    service = DecisionService({backend.name: (4, backend)})
    first = request(actions=[{"type": "RIICHI", "tiles": [0]}])
    assert service.decide(first).action_index == 0
    events = [*first.events, {"kind": "DISCARD", "seat": 0, "tile": 0, "riichi": True},
              {"kind": "DRAW", "seat": 0, "tile": 52}]
    second = request(decision=2, events=events, actions=[{"type": "DISCARD", "tiles": [4]}])
    assert service.decide(second).action_index == 0
    reaches = [event for event, _ in backend.bots[0]["events"] if event["type"] == "reach"]
    assert len(reaches) == 1


def test_sanma_reach_discard_remains_one_server_action():
    backend = FakeBackend([
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
    ])
    service = DecisionService({backend.name: (3, backend)})
    first = request(players=3, actions=[{"type": "RIICHI", "tiles": [0]}])
    assert service.decide(first).action_index == 0
    events = [*first.events, {"kind": "DISCARD", "seat": 0, "tile": 0, "riichi": True},
              {"kind": "DRAW", "seat": 0, "tile": 84}]
    second = request(players=3, decision=2, events=events,
                     actions=[{"type": "DISCARD", "tiles": [32]}], drawn=84)
    assert service.decide(second).action_index == 0
    assert sum(event["type"] == "reach" for event, _ in backend.bots[0]["events"]) == 1


def test_claims_and_kan_match_only_server_issued_choices():
    chi = request(events=[{"kind": "DISCARD", "seat": 1, "tile": 8}],
                  focus={"seat": 1, "tile": 8},
                  actions=[{"type": "PASS"}, {"type": "CHI", "tiles": [0, 4]}])
    assert match_action(chi, {"type": "chi", "actor": 0, "target": 1,
                              "pai": "3m", "consumed": ["1m", "2m"]}) == 1
    kan = request(actions=[{"type": "CLOSED_KAN", "tiles": [0, 1, 2, 3]}])
    assert match_action(kan, {"type": "ankan", "actor": 0,
                              "consumed": ["1m"] * 4}) == 0
    added = request(actions=[{"type": "ADDED_KAN", "tiles": [3]}],
                    melds=[{"kind": "PON", "tiles": [0, 1, 2]}])
    assert match_action(added, {"type": "kakan", "actor": 0, "pai": "1m",
                                "consumed": ["1m"] * 3}) == 0


def test_sanma_north_extraction_is_a_separate_backend():
    backend = FakeBackend([{"type": "kita", "actor": 0}])
    service = DecisionService({backend.name: (3, backend)})
    north = 120
    position = request(players=3, events=[{"kind": "DRAW", "seat": 0, "tile": north}],
                       actions=[{"type": "NUKI", "tiles": [north]}], drawn=north)
    assert service.decide(position).action_index == 0
    assert face(north) == "N"
    assert service.backends[backend.name][1] is backend


def test_table_and_seat_sessions_are_isolated():
    backend = FakeBackend([{"type": "none"}, {"type": "none"}, {"type": "none"}])
    service = DecisionService({backend.name: (4, backend)})
    other = UUID("00000000-0000-0000-0000-000000000002")
    for table, seat in ((TABLE, 0), (TABLE, 1), (other, 0)):
        position = request(table=table, seat=seat,
                           actions=[{"type": "PASS"}],
                           events=[{"kind": "DISCARD", "seat": (seat + 1) % 4, "tile": 0}])
        assert service.decide(position).action_index == 0
    assert len(backend.bots) == 3
    assert len({id(bot) for bot in backend.bots}) == 3


def test_late_request_from_old_session_keeps_new_session_state():
    backend = FakeBackend([{"type": "none"}] * 3)
    service = DecisionService({backend.name: (4, backend)})
    other_session = UUID("00000000-0000-0000-0000-000000000012")
    first = request(actions=[{"type": "PASS"}],
                    events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
    newer = request(session=other_session, actions=[{"type": "PASS"}],
                    events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
    service.decide(first)
    new_answer = service.decide(newer)
    late = request(decision=2, actions=[{"type": "PASS"}],
                   events=[*first.events, {"kind": "DISCARD", "seat": 1, "tile": 4}])
    service.decide(late)
    assert service.decide(newer) == new_answer
    assert len(service.sessions) == 2
    assert len(backend.bots[1]["events"]) == 3


def test_different_sessions_infer_concurrently():
    barrier = Barrier(2, timeout=3)

    class ConcurrentBackend(FakeBackend):
        def react(self, bot, event, can_act):
            if can_act:
                barrier.wait()
                return {"type": "none"}
            return None

    service = DecisionService({"fake": (4, ConcurrentBackend([]))})
    positions = [request(table=UUID(f"00000000-0000-0000-0000-{table:012d}"),
                         actions=[{"type": "PASS"}],
                         events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
                 for table in (1, 2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(service.decide, positions))
    assert [answer.action_index for answer in answers] == [0, 0]


def test_one_session_serializes_requests():
    entered = Event()
    release = Event()
    calls = []

    class BlockingBackend(FakeBackend):
        def react(self, bot, event, can_act):
            if can_act:
                calls.append(event)
                if len(calls) == 1:
                    entered.set()
                    assert release.wait(3)
                return {"type": "none"}
            return None

    service = DecisionService({"fake": (4, BlockingBackend([]))})
    first = request(actions=[{"type": "PASS"}],
                    events=[{"kind": "DISCARD", "seat": 1, "tile": 0}])
    second = request(decision=2, actions=[{"type": "PASS"}],
                     events=[*first.events, {"kind": "DISCARD", "seat": 1, "tile": 4}])
    with ThreadPoolExecutor(max_workers=2) as pool:
        initial = pool.submit(service.decide, first)
        assert entered.wait(3)
        following = pool.submit(service.decide, second)
        try:
            assert not following.done()
            assert len(calls) == 1
        finally:
            release.set()
        assert initial.result().action_index == 0
        assert following.result().action_index == 0
    assert len(calls) == 2


def test_illegal_action_and_changed_history_are_rejected():
    backend = FakeBackend([
        {"type": "pon", "actor": 0, "target": 1, "pai": "1m", "consumed": ["1m", "1m"]},
        {"type": "none"},
    ])
    service = DecisionService({backend.name: (4, backend)})
    with pytest.raises(DecisionError) as error:
        service.decide(request())
    assert error.value.status == 502
    assert error.value.detail == "bot backend failed to produce a legal decision"
    valid = request(events=[{"kind": "DISCARD", "seat": 1, "tile": 0}],
                    actions=[{"type": "PASS"}])
    service.decide(valid)
    with pytest.raises(DecisionError) as error:
        service.decide(request(decision=2, events=[{"kind": "DISCARD", "seat": 1, "tile": 4}],
                               actions=[{"type": "PASS"}]))
    assert error.value.status == 409


def test_sanma_mjai_uses_four_slot_runtime_shape():
    position = request(players=3, actions=[{"type": "NUKI", "tiles": [120]}])
    from mchjong_mortal_adapter.mjai import opening_event

    native = opening_event(position)
    assert len(native["scores"]) == len(native["tehais"]) == 3
    padded = to_libriichi3p(native)
    assert padded["scores"] == [35000, 35000, 35000, 0]
    assert padded["tehais"][3] == ["?"] * 13
    assert native["scores"] == [35000] * 3
    assert to_libriichi3p({"type": "kita", "actor": 0}) == {
        "type": "nukidora", "actor": 0, "pai": "N",
    }
    assert from_libriichi3p({"type": "nukidora", "actor": 0, "pai": "N"}) == {
        "type": "kita", "actor": 0,
    }


def test_delayed_kan_dora_after_discard_precedes_dahai():
    backend = FakeBackend([{"type": "none"}, {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}])
    service = DecisionService({backend.name: (4, backend)})
    reaction = request(
        events=[{"kind": "DISCARD", "seat": 1, "tile": 0}, {"kind": "DORA", "tile": 112}],
        focus={"seat": 1, "tile": 0},
        actions=[{"type": "PASS"}],
    )
    assert service.decide(reaction).action_index == 0
    # After start_game and start_kyoku, dora precedes dahai and only dahai gets can_act=True.
    fed = backend.bots[0]["events"][2:]
    assert [event["type"] for event, _ in fed] == ["dora", "dahai"]
    assert [can_act for _, can_act in fed] == [False, True]

    follow_up = request(
        decision=2,
        events=[
            *reaction.events,
            {"kind": "DISCARD", "seat": 2, "tile": 4},
            {"kind": "DORA", "tile": 116},
            {"kind": "DORA", "tile": 120},
            {"kind": "DRAW", "seat": 0, "tile": 52},
        ],
        actions=[{"type": "DISCARD", "tiles": [0]}],
    )
    assert service.decide(follow_up).action_index == 0
    delta_fed = backend.bots[0]["events"][4:]
    assert [event["type"] for event, _ in delta_fed] == ["dora", "dora", "dahai", "tsumo"]
    assert [can_act for _, can_act in delta_fed] == [False, False, False, True]


def test_split_delayed_dora_http_rebuild_matches_unsplit_history():
    for already_has_dora in (False, True):
        first_events = [{"kind": "DISCARD", "seat": 1, "tile": 0}]
        if already_has_dora:
            first_events.append({"kind": "DORA", "tile": 112})
        complete = [*first_events, {"kind": "DORA", "tile": 116}, {"kind": "DRAW", "seat": 0, "tile": 52}]
        discard = {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}
        split = FakeBackend([{"type": "none"}, discard])
        whole = FakeBackend([discard])
        closed = []
        split.close_bot = closed.append
        first = request(events=first_events, focus={"seat": 1, "tile": 0}, actions=[{"type": "PASS"}])
        final = request(decision=2, events=complete)
        with TestClient(create_app(DecisionService({split.name: (4, split)}))) as client:
            assert client.post("/v1/decisions", json=first.model_dump(mode="json")).json()["action_index"] == 0
            split_response = client.post("/v1/decisions", json=final.model_dump(mode="json"))
            assert split_response.status_code == 200
            assert closed == [split.bots[0]]
        with TestClient(create_app(DecisionService({whole.name: (4, whole)}))) as client:
            whole_response = client.post("/v1/decisions", json=final.model_dump(mode="json"))
        assert whole_response.status_code == 200
        assert split_response.json() == whole_response.json()
        assert len(split.bots) == 2
        assert split.bots[1]["events"] == whole.bots[0]["events"]
        assert [event["type"] for event, _ in split.bots[1]["events"][-3:]] == ["dora", "dahai", "tsumo"]


def test_pending_reach_divergence_rebuilds_bot_from_history():
    backend = FakeBackend([
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": False},
    ])
    service = DecisionService({backend.name: (4, backend)})
    first = request(actions=[{"type": "RIICHI", "tiles": [0]}])
    assert service.decide(first).action_index == 0

    diverged = request(
        decision=2,
        events=[
            *first.events,
            {"kind": "DISCARD", "seat": 0, "tile": 0, "riichi": False},
            {"kind": "DRAW", "seat": 0, "tile": 52},
        ],
        actions=[{"type": "DISCARD", "tiles": [4]}],
    )
    assert service.decide(diverged).action_index == 0
    assert len(backend.bots) == 2
    rebuilt_types = [event["type"] for event, _ in backend.bots[1]["events"]]
    assert rebuilt_types == ["start_game", "start_kyoku", "tsumo", "dahai", "tsumo"]
    key = diverged.table_id, diverged.session_id, diverged.seat, diverged.bot_id
    assert service.sessions[key].pending_reach is False


def test_cli_parse_args_modes():
    four_only = parse_args([
        "--mortal-checkout", "Mortal", "--model-4p", "mortal.pth", "--libriichi-4p-path", "lib4",
    ])
    assert four_only.mortal_checkout is not None and four_only.sanma_runtime is None
    assert four_only.log_level == "info"

    three_only = parse_args(["--sanma-runtime", "akagi3", "--log-level", "debug"])
    assert three_only.mortal_checkout is None and str(three_only.sanma_runtime) == "akagi3"
    assert three_only.log_level == "debug"

    both = parse_args([
        "--mortal-checkout", "Mortal", "--model-4p", "mortal.pth",
        "--libriichi-4p-path", "lib4", "--sanma-runtime", "akagi3",
    ])
    assert both.mortal_checkout is not None and both.sanma_runtime is not None

    with pytest.raises(SystemExit):
        parse_args([])
    with pytest.raises(SystemExit):
        parse_args(["--mortal-checkout", "Mortal"])


def test_illegal_action_logs_diagnostic_context(caplog):
    backend = FakeBackend([{"type": "pon", "actor": 0, "target": 1, "pai": "1m", "consumed": ["1m", "1m"]}])
    service = DecisionService({backend.name: (4, backend)})
    with caplog.at_level(logging.WARNING, logger="mchjong_mortal_adapter.service"):
        with pytest.raises(DecisionError) as error:
            service.decide(request(decision=7))
    assert error.value.status == 502
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("bot_id=fake" in message and "decision=7" in message and "'pon'" in message for message in warnings)


def test_registered_bot_custom_metadata_and_validation():
    backend = FakeBackend([{"type": "none"}, {"type": "none"}])
    registered = RegisteredBot(
        id="custom-4p",
        name="Mortal Custom",
        player_count=4,
        presets=("TENHOU_4", "MAHJONG_SOUL_4"),
        backend=backend,
    )
    service = DecisionService([registered])
    client = TestClient(create_app(service))
    assert client.get("/v1/bots").json() == {
        "protocol_version": PROTOCOL_VERSION,
        "bots": [{
            "id": "custom-4p",
            "name": "Mortal Custom",
            "player_count": 4,
            "presets": ["TENHOU_4", "MAHJONG_SOUL_4"],
        }],
    }
    body = request(
        bot_id="custom-4p",
        events=[{"kind": "DISCARD", "seat": 1, "tile": 0}],
        actions=[{"type": "PASS"}],
    ).model_dump(mode="json")
    assert client.post("/v1/decisions", json={**body, "preset": "MAHJONG_SOUL_4"}).status_code == 200
    assert client.post("/v1/decisions", json={**body, "preset": "WRC", "decision": 2}).status_code == 422

    with pytest.raises(ValueError, match="invalid bot id"):
        RegisteredBot(id="Bad Id", name="X", player_count=4, presets=("TENHOU_4",), backend=backend)
    with pytest.raises(ValueError, match="do not match 3 players"):
        RegisteredBot(id="bad-preset", name="X", player_count=3, presets=("TENHOU_4",), backend=backend)


def test_mjai_subprocess_backend_lifecycle_reach_and_timeout():
    bot_script = (
        "import json, os, sys\n"
        "seat = int(os.environ['AKAGI_PLAYER_ID'])\n"
        "arg_seat = int(sys.argv[1])\n"
        "assert seat == arg_seat\n"
        "reach_next = False\n"
        "for raw in sys.stdin:\n"
        "    ev = json.loads(raw)\n"
        "    t = ev['type']\n"
        "    if t == 'reach':\n"
        "        out = {'type': 'dahai', 'actor': seat, 'pai': '1m', 'tsumogiri': False}\n"
        "    elif t == 'tsumo' and ev.get('can_act'):\n"
        "        if not reach_next:\n"
        "            reach_next = True\n"
        "            out = {'type': 'reach', 'actor': seat}\n"
        "        else:\n"
        "            out = {'type': 'dahai', 'actor': seat, 'pai': '2m', 'tsumogiri': False}\n"
        "    else:\n"
        "        out = {'type': 'none'}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    backend = MjaiSubprocessBackend(
        "py-mjai",
        [sys.executable, "-c", bot_script, "{seat}"],
        timeout_seconds=3.0,
        include_can_act=True,
    )
    service = DecisionService([
        RegisteredBot(id="py-mjai", name="Python MJAI", player_count=4, presets=("TENHOU_4",), backend=backend)
    ])

    first = request(bot_id="py-mjai", actions=[{"type": "RIICHI", "tiles": [0]}])
    assert service.decide(first).action_index == 0
    key = first.table_id, first.session_id, first.seat, first.bot_id
    first_proc = service.sessions[key].bot.proc
    assert first_proc.poll() is None

    second = request(
        bot_id="py-mjai",
        decision=2,
        events=[
            *first.events,
            {"kind": "DISCARD", "seat": 0, "tile": 0, "riichi": True},
            {"kind": "DRAW", "seat": 0, "tile": 52},
        ],
        actions=[{"type": "DISCARD", "tiles": [4]}],
    )
    assert service.decide(second).action_index == 0
    assert service.sessions[key].bot.proc is first_proc

    next_hand = request(bot_id="py-mjai", hand=1, decision=3, actions=[{"type": "RIICHI", "tiles": [0]}])
    assert service.decide(next_hand).action_index == 0
    assert first_proc.poll() is not None
    second_proc = service.sessions[key].bot.proc
    assert second_proc is not first_proc and second_proc.poll() is None

    service.close()
    assert second_proc.poll() is not None

    slow_script = "import time; time.sleep(5)"
    slow_backend = MjaiSubprocessBackend(
        "slow-mjai", [sys.executable, "-c", slow_script], timeout_seconds=0.15
    )
    slow_service = DecisionService([
        RegisteredBot(id="slow-mjai", name="Slow MJAI", player_count=4, presets=("TENHOU_4",), backend=slow_backend)
    ])
    with pytest.raises(DecisionError) as error:
        slow_service.decide(request(bot_id="slow-mjai"))
    assert error.value.status == 504
    assert error.value.detail == "bot backend timed out"
    assert slow_service.sessions == {}


def test_http_invalid_client_event_is_422_without_starting_backend():
    backend = FakeBackend([])
    with TestClient(create_app(DecisionService({backend.name: (3, backend)}))) as client:
        events = [{"kind": "NUKI", "seat": 1, "tile": 116}]
        response = client.post("/v1/decisions", json=request(players=3, events=events).model_dump(mode="json"))
    assert response.status_code == 422
    assert response.json() == {"detail": "North extraction requires a North tile at a three-player table"}
    assert backend.bots == []


def test_http_backend_failure_statuses_hide_stderr_and_paths(tmp_path, caplog):
    private = str(tmp_path / "private-model")
    commands = {
        "exit": [sys.executable, "-c", f"import sys; sys.stdin.readline(); print({private!r}, file=sys.stderr, flush=True); sys.exit(9)"],
        "invalid-json": [sys.executable, "-c", f"import sys; sys.stdin.readline(); print({private!r}, flush=True)"],
        "timeout": [sys.executable, "-c", "import time; time.sleep(5)"],
        "missing": [private],
    }
    cases = [
        ("exit", 502, "bot backend failed to produce a legal decision"),
        ("invalid-json", 502, "bot backend failed to produce a legal decision"),
        ("timeout", 504, "bot backend timed out"),
        ("missing", 503, "bot backend is unavailable"),
    ]
    for failure, status, detail in cases:
        caplog.clear()
        backend = MjaiSubprocessBackend("external", commands[failure], timeout_seconds=0.2 if failure == "timeout" else 3)
        service = DecisionService({backend.name: (4, backend)})
        with TestClient(create_app(service)) as client:
            response = client.post("/v1/decisions", json=request(bot_id="external").model_dump(mode="json"))
        assert response.status_code == status
        assert response.json() == {"detail": detail}
        assert "private-model" not in response.text
        if failure in ("exit", "invalid-json"):
            assert "private-model" in caplog.text
        assert service.sessions == {}
