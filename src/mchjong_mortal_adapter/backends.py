"""Load external Mortal code or mjai subprocesses and manage bot lifecycles."""

import importlib
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import platform
import queue
import re
import subprocess
import sys
import sysconfig
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import UPSTREAM_REVISION
from .onnx_engine import OnnxMortalEngine
from .sanma_protocol import from_libriichi3p, to_libriichi3p

LOGGER = logging.getLogger(__name__)

VALID_BOT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PRESETS_BY_PLAYERS: dict[int, frozenset[str]] = {
    4: frozenset({"TENHOU_4", "MAHJONG_SOUL_4", "M_LEAGUE", "JPML_A", "WRC"}),
    3: frozenset({"TENHOU_3", "MAHJONG_SOUL_3"}),
}
DEFAULT_PRESETS: dict[int, tuple[str, ...]] = {
    4: ("TENHOU_4", "MAHJONG_SOUL_4"),
    3: ("TENHOU_3", "MAHJONG_SOUL_3"),
}
RUNTIME_IMPORT_LOCK = threading.RLock()


class BackendUnavailable(RuntimeError):
    """The configured backend could not be started."""


class BotBackend(Protocol):
    name: str

    def new_bot(self, seat: int) -> object: ...
    def react(self, bot: object, event: dict, can_act: bool) -> dict | None: ...
    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]: ...


@dataclass(frozen=True)
class RegisteredBot:
    id: str
    name: str
    player_count: int
    presets: tuple[str, ...]
    backend: BotBackend

    def __post_init__(self) -> None:
        if not VALID_BOT_ID.match(self.id):
            raise ValueError(f"invalid bot id: {self.id!r}")
        if not self.name.strip() or len(self.name) > 64:
            raise ValueError(f"invalid bot display name: {self.name!r}")
        if self.player_count not in PRESETS_BY_PLAYERS:
            raise ValueError(f"unsupported player_count: {self.player_count}")
        presets = tuple(self.presets)
        if not presets:
            raise ValueError("presets must not be empty")
        allowed = PRESETS_BY_PLAYERS[self.player_count]
        invalid = [preset for preset in presets if preset not in allowed]
        if invalid:
            raise ValueError(f"presets {invalid!r} do not match {self.player_count} players")
        object.__setattr__(self, "presets", presets)


@contextmanager
def runtime_import_path(path: Path):
    with RUNTIME_IMPORT_LOCK:
        original = sys.path[:]
        sys.path.insert(0, str(path))
        try:
            yield
        finally:
            sys.path[:] = original


def _find_extension(root: Path, module_name: str) -> Path:
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    platform_tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if sys.platform == "win32":
        arch = {"win32": "i686", "win_amd64": "x86_64", "win_arm64": "aarch64"}.get(platform_tag, arch)
        target = f"{arch}-pc-windows-msvc"
    elif sys.platform == "darwin":
        target = f"{arch}-apple-darwin"
    else:
        libc = "musl" if "musl" in (sysconfig.get_config_var("SOABI") or "") else "gnu"
        target = f"{arch}-unknown-linux-{libc}" if sys.platform == "linux" else platform_tag
    names = [f"{module_name}-{version}-{tag}{suffix}" for tag in (target, platform_tag)]
    names.extend(module_name + ext for ext in importlib.machinery.EXTENSION_SUFFIXES if ext != suffix)
    names.append(module_name + suffix)
    if root.is_file():
        if root.name in names or (root.name == "__init__.py" and root.parent.name == module_name):
            return root
        raise ValueError(f"{root} is incompatible with {module_name} on {platform_tag} Python {version}")
    for name in names:
        if (root / name).is_file():
            return root / name
        if matches := sorted(root.rglob(name)):
            if len(matches) != 1:
                raise ValueError(f"multiple {module_name} binaries found in {root}; specify the exact file")
            return matches[0]
    package = root / module_name / "__init__.py"
    if package.is_file():
        return package
    packages = sorted(root.rglob(f"{module_name}/__init__.py"))
    if len(packages) == 1:
        return packages[0]
    raise ValueError(f"no unique compatible {module_name} extension in {root} for {platform_tag} Python {version}")


def load_runtime_extension(root: Path, module_name: str):
    root = root.resolve(strict=True)
    with RUNTIME_IMPORT_LOCK:
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            origin = Path(loaded.__file__).resolve()
            if origin == root or (root.is_dir() and origin.is_relative_to(root)):
                return loaded
            raise ValueError(f"{module_name} was loaded from a different runtime")
        path = _find_extension(root, module_name)
        loader = None if path.suffix == ".py" else importlib.machinery.ExtensionFileLoader(module_name, str(path))
        spec = importlib.util.spec_from_file_location(module_name, path, loader=loader)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {module_name} from {path}")
        prefix = module_name + "."
        previous = {name: value for name, value in sys.modules.copy().items() if name.startswith(prefix)}
        with runtime_import_path(path.parent):
            try:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
            except BaseException:
                for name in tuple(sys.modules):
                    if name == module_name or name.startswith(prefix):
                        del sys.modules[name]
                sys.modules.update(previous)
                raise
        return module


def _revision(checkout: Path, expected: str, name: str) -> Path:
    checkout = checkout.resolve(strict=True)
    revision = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if revision != expected:
        raise ValueError(f"unsupported {name} revision {revision}; expected {expected}")
    return checkout


def _source_module(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"source module is missing: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FourPlayerBackend:
    def __init__(self, checkout: Path, model_path: Path, libriichi_path: Path,
                 *, name: str = "mortal-4p", device: str = "cpu"):
        self.name = name
        checkout = _revision(checkout, UPSTREAM_REVISION, "official Mortal")
        libriichi_path = libriichi_path.resolve(strict=True)
        import torch

        load_runtime_extension(libriichi_path, "libriichi")
        consts = importlib.import_module("libriichi.consts")
        if consts.ACTION_SPACE != 46:
            raise ValueError(f"official Mortal action space must be 46, got {consts.ACTION_SPACE}")
        Bot = importlib.import_module("libriichi.mjai").Bot
        model = _source_module("_mchjong_mortal4_model", checkout / "mortal" / "model.py")
        engine_module = _source_module("_mchjong_mortal4_engine", checkout / "mortal" / "engine.py")

        torch.set_num_threads(1)
        state = torch.load(model_path.resolve(strict=True), weights_only=True, map_location="cpu")
        config = state["config"]
        version = config["control"]["version"]
        if version != 4:
            raise ValueError(f"official Mortal model version must be 4, got {version}")
        brain = model.Brain(version=version, **config["resnet"]).eval()
        dqn = model.DQN(version=version).eval()
        brain.load_state_dict(state["mortal"])
        dqn.load_state_dict(state["current_dqn"])
        engine_kwargs: dict[str, object] = {
            "is_oracle": False,
            "version": version,
            "enable_rule_based_agari_guard": True,
        }
        if device != "cpu":
            engine_kwargs["device"] = torch.device(device)
        self.engine = engine_module.MortalEngine(brain, dqn, **engine_kwargs)
        self.Bot = Bot
        self.version = version
        LOGGER.info("Loaded backend %s (version=%s, model=%s)", self.name, self.version, model_path.resolve())

    def new_bot(self, seat: int) -> object:
        return self.Bot(self.engine, seat)

    def react(self, bot: object, event: dict, can_act: bool) -> dict | None:
        result = bot.react(json.dumps(event, separators=(",", ":")), can_act=can_act)
        return json.loads(result) if result is not None else None

    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("Mortal did not choose a reach discard")
        return result, True


class ThreePlayerBackend:
    """Akagi release3p model with its distinctly named libriichi3p extension."""

    def __init__(self, runtime: Path, *, name: str = "mortal-3p",
                 model_path: Path | None = None, device: str = "cpu"):
        self.name = name
        runtime = runtime.resolve(strict=True)
        import torch

        torch.set_num_threads(1)
        load_runtime_extension(runtime, "libriichi3p")
        with runtime_import_path(runtime):
            model = _source_module("_mchjong_akagi3_model", runtime / "model.py")
        consts = importlib.import_module("libriichi3p.consts")
        if consts.ACTION_SPACE != 44 or consts.obs_shape(4) != (775, 34):
            raise ValueError("Akagi sanma runtime must use 44 actions and 775 observation channels")
        resolved_model = (model_path or runtime / "mortal.pth").resolve(strict=True)
        state = torch.load(resolved_model, weights_only=True, map_location="cpu")
        version = state["config"]["control"]["version"]
        if version != 4:
            raise ValueError(f"Akagi sanma model version must be 4, got {version}")
        brain = model.Brain(version=version, **state["config"]["resnet"]).eval()
        dqn = model.DQN(version=version).eval()
        brain.load_state_dict(state["mortal"])
        dqn.load_state_dict(state["current_dqn"])
        model.ot_settings["online"] = False
        engine_kwargs: dict[str, object] = {
            "is_oracle": False,
            "version": version,
            "enable_rule_based_agari_guard": True,
            "name": "mortal3p",
        }
        if device != "cpu":
            engine_kwargs["device"] = torch.device(device)
        self.engine = model.MortalEngine(brain, dqn, **engine_kwargs)
        self.Bot = model.Bot
        self.version = version
        LOGGER.info("Loaded backend %s (version=%s, model=%s, runtime=%s)",
                    self.name, self.version, resolved_model, runtime)

    def new_bot(self, seat: int) -> object:
        return self.Bot(self.engine, seat)

    def react(self, bot: object, event: dict, can_act: bool) -> dict | None:
        result = bot.react(json.dumps(to_libriichi3p(event), separators=(",", ":")),
                           can_act=can_act)
        return from_libriichi3p(json.loads(result)) if result is not None else None

    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("sanma Mortal did not choose a reach discard")
        return result, True


class OnnxFourPlayerBackend:
    """Four-player Mortal inference using ONNX Runtime without PyTorch."""

    def __init__(self, model_path: Path, libriichi_path: Path, *, name: str = "mortal-4p"):
        self.name = name
        libriichi_root = libriichi_path.resolve(strict=True)
        extension = load_runtime_extension(libriichi_root, "libriichi")
        consts = importlib.import_module("libriichi.consts")
        if consts.ACTION_SPACE != 46:
            raise ValueError(f"official Mortal action space must be 46, got {consts.ACTION_SPACE}")
        self.Bot = importlib.import_module("libriichi.mjai").Bot
        self.engine = OnnxMortalEngine(
            model_path,
            action_space=46,
            obs_channels=1012,
            name=name,
        )
        self.version = 4
        LOGGER.info("Loaded ONNX backend %s (model=%s, libriichi=%s)", self.name, model_path.resolve(), extension.__file__)

    def new_bot(self, seat: int) -> object:
        return self.Bot(self.engine, seat)

    def react(self, bot: object, event: dict, can_act: bool) -> dict | None:
        result = bot.react(json.dumps(event, separators=(",", ":")), can_act=can_act)
        return json.loads(result) if result is not None else None

    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("Mortal did not choose a reach discard")
        return result, True


class OnnxThreePlayerBackend:
    """Three-player Mortal v4 inference using ONNX Runtime without PyTorch."""

    def __init__(self, model_path: Path, libriichi3p_path: Path, *, name: str = "mortal-3p"):
        self.name = name
        libriichi3p_root = libriichi3p_path.resolve(strict=True)
        extension = load_runtime_extension(libriichi3p_root, "libriichi3p")
        consts = importlib.import_module("libriichi3p.consts")
        if consts.ACTION_SPACE != 44 or consts.obs_shape(4) != (775, 34):
            raise ValueError("Mortal v4 sanma runtime must use 44 actions and 775 observation channels")
        self.Bot = importlib.import_module("libriichi3p.mjai").Bot
        self.engine = OnnxMortalEngine(
            model_path,
            action_space=44,
            obs_channels=775,
            name=name,
        )
        self.version = 4
        LOGGER.info("Loaded ONNX backend %s (model=%s, libriichi3p=%s)", self.name, model_path.resolve(), extension.__file__)

    def new_bot(self, seat: int) -> object:
        return self.Bot(self.engine, seat)

    def react(self, bot: object, event: dict, can_act: bool) -> dict | None:
        result = bot.react(json.dumps(to_libriichi3p(event), separators=(",", ":")), can_act=can_act)
        return from_libriichi3p(json.loads(result)) if result is not None else None

    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("sanma Mortal did not choose a reach discard")
        return result, True


class OnnxSanmaV5Backend:
    """Native 3-seat mjai. Move candidates, including North robbery, depend on the extension."""

    def __init__(
        self,
        model_path: Path,
        libriichi_path: Path,
        *,
        name: str = "mortal-3p",
        module_name: str = "libriichi_sanma",
    ):
        self.name = name
        libriichi_root = libriichi_path.resolve(strict=True)
        extension = load_runtime_extension(libriichi_root, module_name)
        consts = importlib.import_module(f"{module_name}.consts")
        if consts.ACTION_SPACE != 44 or consts.obs_shape(5) != (780, 34):
            raise ValueError("Sanma v5 runtime must use 44 actions and 780 observation channels")
        self.Bot = importlib.import_module(f"{module_name}.mjai").Bot
        self.engine = OnnxMortalEngine(
            model_path,
            action_space=44,
            obs_channels=780,
            name=name,
            version=5,
        )
        self.version = 5
        LOGGER.info(
            "Loaded ONNX sanma v5 backend %s (model=%s, module=%s, file=%s)",
            self.name, model_path.resolve(), module_name, extension.__file__,
        )

    def new_bot(self, seat: int) -> object:
        return self.Bot(self.engine, seat)

    def react(self, bot: object, event: dict, can_act: bool) -> dict | None:
        result = bot.react(json.dumps(event, separators=(",", ":")), can_act=can_act)
        return json.loads(result) if result is not None else None

    def resolve_reach(self, bot: object, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("sanma v5 Mortal did not choose a reach discard")
        return result, True


@dataclass
class _SubprocessBot:
    proc: subprocess.Popen[str]
    queue: queue.Queue[str | None]
    reader: threading.Thread
    stderr_tail: deque[str]
    stderr_reader: threading.Thread


class MjaiSubprocessBackend:
    """Run an external mjai JSONL stdin/stdout bot process per seat hand."""

    def __init__(self, name: str, command: Sequence[str], *, cwd: Path | None = None,
                 env: Mapping[str, str] | None = None, timeout_seconds: float = 15.0,
                 include_can_act: bool = False):
        if not command:
            raise ValueError("mjai subprocess command must not be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        self.name = name
        self.command = tuple(command)
        self.cwd = cwd.resolve(strict=True) if cwd is not None else None
        self.env = dict(env or {})
        self.timeout_seconds = timeout_seconds
        self.include_can_act = include_can_act
        LOGGER.info("Configured mjai subprocess backend %s (command=%r)", self.name, self.command)

    def new_bot(self, seat: int) -> _SubprocessBot:
        args = [arg.replace("{seat}", str(seat)) for arg in self.command]
        if self.cwd is not None and ("/" in args[0] or "\\" in args[0]):
            args[0] = str(self.cwd / args[0])
        child_env = os.environ.copy()
        child_env["AKAGI_PLAYER_ID"] = str(seat)
        child_env["MJAI_PLAYER_ID"] = str(seat)
        child_env.update(self.env)
        try:
            proc = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1, cwd=self.cwd, env=child_env,
            )
        except OSError as error:
            raise BackendUnavailable(f"cannot start mjai subprocess {self.name}: {error}") from error
        out_queue: queue.Queue[str | None] = queue.Queue()
        stderr_tail: deque[str] = deque(maxlen=20)

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    out_queue.put(line)
            finally:
                out_queue.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip())

        reader = threading.Thread(target=_read_stdout, daemon=True)
        stderr_reader = threading.Thread(target=_read_stderr, daemon=True)
        reader.start()
        stderr_reader.start()
        return _SubprocessBot(
            proc=proc,
            queue=out_queue,
            reader=reader,
            stderr_tail=stderr_tail,
            stderr_reader=stderr_reader,
        )

    def react(self, bot: _SubprocessBot, event: dict, can_act: bool) -> dict | None:
        if bot.proc.stdin is None:
            raise RuntimeError("mjai subprocess stdin is closed")
        payload = dict(event)
        if self.include_can_act:
            payload["can_act"] = can_act
        try:
            bot.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            bot.proc.stdin.flush()
        except OSError as error:
            stderr_note = "; ".join(bot.stderr_tail)
            raise RuntimeError(f"failed to write to mjai subprocess: {error} ({stderr_note})") from error
        try:
            line = bot.queue.get(timeout=self.timeout_seconds)
        except queue.Empty as error:
            raise TimeoutError(
                f"mjai subprocess {self.name} timed out after {self.timeout_seconds:.2f}s: {list(bot.stderr_tail)!r}"
            ) from error
        if line is None:
            bot.stderr_reader.join(timeout=0.2)
            stderr_note = "; ".join(bot.stderr_tail)
            raise RuntimeError(
                f"mjai subprocess {self.name} exited with code {bot.proc.poll()}"
                + (f": {stderr_note}" if stderr_note else "")
            )
        try:
            parsed = json.loads(line)
        except ValueError as error:
            raise RuntimeError(f"invalid mjai subprocess JSON: {line.rstrip()!r}; stderr: {list(bot.stderr_tail)!r}") from error
        if not isinstance(parsed, dict):
            raise ValueError(f"mjai subprocess returned non-object JSON: {parsed!r}; stderr: {list(bot.stderr_tail)!r}")
        return parsed if can_act else None

    def resolve_reach(self, bot: _SubprocessBot, response: dict, seat: int) -> tuple[dict, bool]:
        result = self.react(bot, {"type": "reach", "actor": seat}, True)
        if result is None:
            raise ValueError("mjai subprocess did not choose a reach discard")
        return result, True

    def close_bot(self, bot: _SubprocessBot) -> None:
        proc = bot.proc
        for stream in (proc.stdin,):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
