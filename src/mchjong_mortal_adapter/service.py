"""Long-lived model and isolated table/seat decision sessions."""

import logging
import threading
import time
from dataclasses import dataclass, field
from uuid import UUID

from .backends import BotBackend
from .contracts import PROTOCOL_VERSION, DecisionRequest, DecisionResponse, GameEvent, Opening
from .mjai import events_to_mjai, match_action, opening_event

LOGGER = logging.getLogger(__name__)


class DecisionError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass
class _Session:
    hand_number: int
    opening: Opening
    last_used: float = field(default_factory=time.monotonic)
    bot: object | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    events: list[GameEvent] = field(default_factory=list)
    last_decision: int = -1
    last_request: DecisionRequest | None = None
    last_response: DecisionResponse | None = None
    pending_reach: bool = False


class DecisionService:
    SESSION_TTL_SECONDS = 30 * 60

    def __init__(self, backends: dict[str, tuple[int, BotBackend]]):
        if any(bot_id != backend.name for bot_id, (_, backend) in backends.items()):
            raise ValueError("backend registry ID does not match backend name")
        self.backends = backends
        self.sessions: dict[tuple[UUID, UUID, int, str], _Session] = {}
        self.lock = threading.Lock()

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        if request.protocol_version != PROTOCOL_VERSION:
            LOGGER.warning(
                "Rejected decision: unsupported protocol_version=%s bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.protocol_version, request.bot_id, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(400, f"unsupported protocol version {request.protocol_version}")
        selected = self.backends.get(request.bot_id)
        if selected is None or selected[0] != request.player_count:
            LOGGER.warning(
                "Rejected decision: unavailable bot_id=%s player_count=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.bot_id, request.player_count, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(503, f"bot {request.bot_id} is not available for {request.player_count} players")
        backend = selected[1]
        if request.preset != ("TENHOU_3" if request.player_count == 3 else "TENHOU_4"):
            LOGGER.warning(
                "Rejected decision: unsupported preset=%s bot_id=%s player_count=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.preset, request.bot_id, request.player_count, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(422, f"bot {request.bot_id} does not support preset {request.preset}")
        key = request.table_id, request.session_id, request.seat, request.bot_id
        while True:
            with self.lock:
                now = time.monotonic()
                for old_key, old_session in list(self.sessions.items()):
                    if now - old_session.last_used > self.SESSION_TTL_SECONDS and not old_session.lock.locked():
                        del self.sessions[old_key]
                session = self.sessions.get(key)
                if session is None:
                    session = _Session(hand_number=request.hand_number, opening=request.opening)
                    self.sessions[key] = session
            with session.lock:
                with self.lock:
                    if self.sessions.get(key) is not session:
                        continue
                    session.last_used = time.monotonic()
                return self._decide_locked(request, backend, key, session)

    def _decide_locked(self, request: DecisionRequest, backend: BotBackend,
                       key: tuple[UUID, UUID, int, str], session: _Session) -> DecisionResponse:
        started = time.monotonic()
        if request.hand_number > session.hand_number:
            session.bot = None
            session.hand_number = request.hand_number
            session.opening = request.opening
            session.events = []
            session.last_decision = -1
            session.last_request = None
            session.last_response = None
            session.pending_reach = False
        elif request.hand_number < session.hand_number:
            raise DecisionError(409, "stale hand number")
        if request.decision == session.last_decision:
            if request == session.last_request:
                LOGGER.debug(
                    "Decision cache hit bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s action_index=%s",
                    request.bot_id, request.table_id, request.session_id,
                    request.hand_number, request.seat, request.decision, session.last_response.action_index,
                )
                return session.last_response
            raise DecisionError(409, "same decision token has different inputs")
        if request.decision <= session.last_decision:
            raise DecisionError(409, "stale decision token")
        if (request.opening != session.opening
                or request.events[:len(session.events)] != session.events):
            raise DecisionError(409, "hand history changed within a session")
        delta = request.events[len(session.events):]
        if not delta:
            raise DecisionError(409, "a new decision needs a new game event")
        lines: list[dict] = []
        result: dict | None = None
        try:
            lines = events_to_mjai(delta, request.player_count)
            if session.bot is not None and session.pending_reach:
                first_non_dora = next((idx for idx, line in enumerate(lines) if line["type"] != "dora"), None)
                if (first_non_dora is not None
                        and lines[first_non_dora]["type"] == "reach"
                        and lines[first_non_dora].get("actor") == request.seat):
                    del lines[first_non_dora]
                    session.pending_reach = False
                else:
                    LOGGER.warning(
                        "Rebuilding session after pending reach diverged bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                        request.bot_id, request.table_id, request.session_id,
                        request.hand_number, request.seat, request.decision,
                    )
                    session.bot = None
                    session.pending_reach = False
                    lines = events_to_mjai(request.events, request.player_count)
            if session.bot is None:
                session.bot = backend.new_bot(request.seat)
                backend.react(session.bot, {"type": "start_game", "id": request.seat}, False)
                backend.react(session.bot, opening_event(request), False)
            if not lines:
                raise ValueError("a new decision needs a new game event")
            for line_index, line in enumerate(lines):
                can_act = line_index == len(lines) - 1
                result = backend.react(session.bot, line, can_act)
            if result is None:
                raise ValueError("Mortal did not return a decision")
            reach = result.get("type") == "reach"
            if reach:
                if result.get("actor") != request.seat:
                    raise ValueError("wrong reach actor")
                result, session.pending_reach = backend.resolve_reach(session.bot, result, request.seat)
            index = match_action(request, result, reach=reach)
            answer = DecisionResponse(
                protocol_version=PROTOCOL_VERSION,
                bot_id=request.bot_id,
                table_id=request.table_id, session_id=request.session_id,
                hand_number=request.hand_number,
                seat=request.seat, decision=request.decision,
                action_index=index,
            )
        except Exception as error:
            # The bot may already have consumed events; rebuild from the next full history.
            with self.lock:
                if self.sessions.get(key) is session:
                    del self.sessions[key]
            elapsed_ms = (time.monotonic() - started) * 1000.0
            LOGGER.warning(
                "Decision failed bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s elapsed_ms=%.1f error=%s raw_result=%r tail_lines=%r legal_actions=%r",
                request.bot_id, request.table_id, request.session_id,
                request.hand_number, request.seat, request.decision, elapsed_ms,
                error, result, lines[-4:], [(action.type, action.tiles) for action in request.legal_actions],
            )
            raise DecisionError(422, str(error)) from error
        session.events = list(request.events)
        session.last_decision = request.decision
        session.last_request = request
        session.last_response = answer
        elapsed_ms = (time.monotonic() - started) * 1000.0
        LOGGER.debug(
            "Decision ok bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s action_index=%s action_type=%s elapsed_ms=%.1f",
            request.bot_id, request.table_id, request.session_id,
            request.hand_number, request.seat, request.decision,
            answer.action_index, request.legal_actions[answer.action_index].type, elapsed_ms,
        )
        return answer
