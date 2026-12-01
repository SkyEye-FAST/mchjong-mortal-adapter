"""Long-lived model and isolated table/seat decision sessions."""

import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from uuid import UUID

from .backends import DEFAULT_PRESETS, BackendUnavailable, BotBackend, RegisteredBot
from .contracts import PROTOCOL_VERSION, DecisionRequest, DecisionResponse, GameEvent, Opening
from .mjai import events_to_mjai, match_action, opening_event, validate_action_tiles

LOGGER = logging.getLogger(__name__)


class DecisionError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _close_bot(backend: BotBackend, bot: object | None) -> None:
    if bot is None:
        return
    closer = getattr(backend, "close_bot", None)
    if closer is None:
        return
    try:
        closer(bot)
    except Exception:
        LOGGER.exception("Failed to close bot for backend %s", backend.name)


@dataclass
class _Session:
    hand_number: int
    opening: Opening
    backend: BotBackend
    last_used: float = field(default_factory=time.monotonic)
    bot: object | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    events: list[GameEvent] = field(default_factory=list)
    mjai_history: list[dict] = field(default_factory=list)
    last_decision: int = -1
    last_request: DecisionRequest | None = None
    last_response: DecisionResponse | None = None
    pending_reach: bool = False


class DecisionService:
    SESSION_TTL_SECONDS = 30 * 60

    def __init__(
        self,
        backends: Mapping[str, tuple[int, BotBackend] | RegisteredBot] | Sequence[RegisteredBot],
        *,
        session_ttl_seconds: float = SESSION_TTL_SECONDS,
    ):
        if not math.isfinite(session_ttl_seconds) or session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be finite and positive")
        bots: dict[str, RegisteredBot] = {}
        if isinstance(backends, Mapping):
            for bot_id, entry in backends.items():
                if isinstance(entry, RegisteredBot):
                    if bot_id != entry.id:
                        raise ValueError("backend registry ID does not match RegisteredBot id")
                    registered = entry
                else:
                    count, backend = entry
                    if bot_id != backend.name:
                        raise ValueError("backend registry ID does not match backend name")
                    registered = RegisteredBot(
                        id=bot_id,
                        name=backend.name.replace("-", " ").title(),
                        player_count=count,
                        presets=DEFAULT_PRESETS[count],
                        backend=backend,
                    )
                bots[registered.id] = registered
        else:
            for registered in backends:
                if registered.id in bots:
                    raise ValueError(f"duplicate bot id: {registered.id}")
                bots[registered.id] = registered
        self.bots = bots
        self.session_ttl_seconds = session_ttl_seconds
        self.sessions: dict[tuple[UUID, UUID, int, str], _Session] = {}
        self.lock = threading.Lock()

    @property
    def backends(self) -> dict[str, tuple[int, BotBackend]]:
        return {bot.id: (bot.player_count, bot.backend) for bot in self.bots.values()}

    def close(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for session in sessions:
            with session.lock:
                _close_bot(session.backend, session.bot)
                session.bot = None

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        if request.protocol_version != PROTOCOL_VERSION:
            LOGGER.warning(
                "Rejected decision: unsupported protocol_version=%s bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.protocol_version, request.bot_id, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(400, f"unsupported protocol version {request.protocol_version}")
        registered = self.bots.get(request.bot_id)
        if registered is None or registered.player_count != request.player_count:
            LOGGER.warning(
                "Rejected decision: unavailable bot_id=%s player_count=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.bot_id, request.player_count, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(503, f"bot {request.bot_id} is not available for {request.player_count} players")
        backend = registered.backend
        if request.preset not in registered.presets:
            LOGGER.warning(
                "Rejected decision: unsupported preset=%s bot_id=%s player_count=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s",
                request.preset, request.bot_id, request.player_count, request.table_id,
                request.session_id, request.hand_number, request.seat, request.decision,
            )
            raise DecisionError(422, f"bot {request.bot_id} does not support preset {request.preset}")
        try:
            opening = opening_event(request)
            validate_action_tiles(request)
            history = events_to_mjai(request.events, request.player_count)
        except ValueError as error:
            raise DecisionError(422, str(error)) from error
        key = request.table_id, request.session_id, request.seat, request.bot_id
        while True:
            evicted: list[_Session] = []
            with self.lock:
                now = time.monotonic()
                for old_key, old_session in list(self.sessions.items()):
                    if now - old_session.last_used > self.session_ttl_seconds and not old_session.lock.locked():
                        evicted.append(self.sessions.pop(old_key))
                session = self.sessions.get(key)
                if session is None:
                    session = _Session(hand_number=request.hand_number, opening=request.opening, backend=backend)
                    self.sessions[key] = session
            for old_session in evicted:
                with old_session.lock:
                    _close_bot(old_session.backend, old_session.bot)
                    old_session.bot = None
            with session.lock:
                with self.lock:
                    if self.sessions.get(key) is not session:
                        continue
                    session.last_used = time.monotonic()
                return self._decide_locked(request, backend, key, session, opening, history)

    def _decide_locked(self, request: DecisionRequest, backend: BotBackend,
                       key: tuple[UUID, UUID, int, str], session: _Session,
                       opening: dict, history: list[dict]) -> DecisionResponse:
        started = time.monotonic()
        if request.hand_number > session.hand_number:
            _close_bot(backend, session.bot)
            session.bot = None
            session.hand_number = request.hand_number
            session.opening = request.opening
            session.events = []
            session.mjai_history = []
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
        if len(request.events) == len(session.events):
            raise DecisionError(409, "a new decision needs a new game event")
        consumed = len(session.mjai_history)
        lines = history[consumed:]
        result: dict | None = None
        try:
            if session.bot is not None and history[:consumed] != session.mjai_history:
                LOGGER.debug("Rebuilding %s bot after delayed kan dora changed replay order", request.bot_id)
                _close_bot(backend, session.bot)
                session.bot = None
                session.pending_reach = False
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
                    _close_bot(backend, session.bot)
                    session.bot = None
                    session.pending_reach = False
            if session.bot is None:
                lines = history
                session.bot = backend.new_bot(request.seat)
                backend.react(session.bot, {"type": "start_game", "id": request.seat}, False)
                backend.react(session.bot, opening, False)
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
            _close_bot(backend, session.bot)
            session.bot = None
            elapsed_ms = (time.monotonic() - started) * 1000.0
            LOGGER.warning(
                "Decision failed bot_id=%s table_id=%s session_id=%s hand=%s seat=%s decision=%s elapsed_ms=%.1f error=%s raw_result=%r tail_lines=%r legal_actions=%r",
                request.bot_id, request.table_id, request.session_id,
                request.hand_number, request.seat, request.decision, elapsed_ms,
                error, result, lines[-4:], [(action.type, action.tiles) for action in request.legal_actions],
            )
            if isinstance(error, TimeoutError):
                raise DecisionError(504, "bot backend timed out") from error
            if isinstance(error, BackendUnavailable):
                raise DecisionError(503, "bot backend is unavailable") from error
            raise DecisionError(502, "bot backend failed to produce a legal decision") from error
        session.events = list(request.events)
        session.mjai_history = history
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
