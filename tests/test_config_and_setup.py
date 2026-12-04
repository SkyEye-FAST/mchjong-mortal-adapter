import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from mchjong_mortal_adapter.api import create_app
from mchjong_mortal_adapter.cli import default_config_path, parse_args
from mchjong_mortal_adapter.config import instantiate_bots, load_config
from mchjong_mortal_adapter.contracts import PROTOCOL_VERSION
from mchjong_mortal_adapter.service import DecisionService


class _PassBackend:
    name = "fake"

    def new_bot(self, seat):
        return {"seat": seat}

    def react(self, bot, event, can_act):
        return {"type": "none"} if can_act else None

    def resolve_reach(self, bot, response, seat):
        raise AssertionError("unexpected reach")


def _load_module(relative):
    path = Path(__file__).resolve().parent.parent / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_config_parses_all_bot_kinds_and_resolves_relative_paths(tmp_path):
    (tmp_path / "mortal").mkdir()
    (tmp_path / "model.pth").touch()
    (tmp_path / "lib4").mkdir()
    (tmp_path / "akagi3").mkdir()
    (tmp_path / "botdir").mkdir()

    cfg_file = tmp_path / "adapter.toml"
    cfg_file.write_text(
        """
[server]
host = "0.0.0.0"
port = 9000
log_level = "debug"
session_ttl_seconds = 600
auth_token = "top-secret"

[[bots]]
id = "mortal-4p"
name = "Mortal 4P"
kind = "mortal-4p"
mortal_checkout = "mortal"
model_path = "model.pth"
libriichi_path = "lib4"

[[bots]]
id = "mortal-3p"
kind = "akagi-3p"
runtime_path = "akagi3"

[[bots]]
id = "sub-4p"
name = "Subprocess 4P"
kind = "mjai-subprocess"
player_count = 4
presets = ["TENHOU_4", "MAHJONG_SOUL_4"]
command = ["python", "bot.py", "{seat}"]
cwd = "botdir"
env = { MODE = "fast" }
timeout_seconds = 5.0
include_can_act = true
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 9000
    assert cfg.server.log_level == "debug"
    assert cfg.server.session_ttl_seconds == 600.0
    assert cfg.server.auth_token == "top-secret"

    assert len(cfg.bots) == 3
    b4, b3, bsub = cfg.bots
    assert b4.mortal_checkout == (tmp_path / "mortal").resolve()
    assert b4.model_path == (tmp_path / "model.pth").resolve()
    assert b4.libriichi_path == (tmp_path / "lib4").resolve()
    assert b4.presets == ("TENHOU_4", "MAHJONG_SOUL_4")
    assert b3.name == "Mortal 3P"
    assert b3.runtime_path == (tmp_path / "akagi3").resolve()
    assert b3.presets == ("TENHOU_3", "MAHJONG_SOUL_3")
    assert bsub.command == ("python", "bot.py", "{seat}")
    assert bsub.cwd == (tmp_path / "botdir").resolve()
    assert bsub.env == {"MODE": "fast"}
    assert bsub.include_can_act is True

    registered = instantiate_bots([bsub])
    assert len(registered) == 1 and registered[0].id == "sub-4p"


def test_load_config_validation_errors(tmp_path):
    empty = tmp_path / "empty.toml"
    empty.write_text("[server]\nport = 8791\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        load_config(empty)

    dup = tmp_path / "dup.toml"
    dup.write_text(
        """
[[bots]]
id = "dup"
kind = "mjai-subprocess"
player_count = 4
command = ["echo"]

[[bots]]
id = "dup"
kind = "mjai-subprocess"
player_count = 4
command = ["echo"]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate bot id"):
        load_config(dup)

    bad_kind = tmp_path / "bad_kind.toml"
    bad_kind.write_text('[[bots]]\nid = "x"\nkind = "unknown"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="kind must be"):
        load_config(bad_kind)


def test_cli_parse_args_with_config_and_overrides():
    parsed = parse_args(["--config", "adapter.toml", "--port", "9999", "--auth-token", "tok"])
    assert str(parsed.config) == "adapter.toml"
    assert parsed.port == 9999
    assert parsed.auth_token == "tok"
    assert parsed.host is None

    with pytest.raises(SystemExit):
        parse_args(["--config", "adapter.toml", "--sanma-runtime", "akagi3"])


def test_bearer_auth_protects_bots_and_decisions_but_allows_health():
    backend = _PassBackend()
    app = create_app(DecisionService({backend.name: (4, backend)}), auth_token="secret-token")
    client = TestClient(app)

    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/bots").status_code == 401
    assert client.get("/v1/bots", headers={"Authorization": "Bearer wrong"}).status_code == 401

    headers = {"Authorization": "Bearer secret-token"}
    assert client.get("/v1/bots", headers=headers).status_code == 200

    body = {
        "protocol_version": PROTOCOL_VERSION,
        "bot_id": "fake",
        "preset": "TENHOU_4",
        "table_id": str(UUID(int=1)),
        "session_id": str(UUID(int=2)),
        "hand_number": 0,
        "seat": 0,
        "player_count": 4,
        "decision": 1,
        "opening": {
            "round": 0, "dealer": 0, "honba": 0, "riichi_sticks": 0,
            "scores": [25000, 25000, 25000, 25000],
            "hand": list(range(0, 52, 4)),
            "dora_marker": 108,
        },
        "events": [{"kind": "DISCARD", "seat": 1, "tile": 0}],
        "legal_actions": [{"type": "PASS"}],
        "focus": None,
        "drawn_tile": None,
        "melds": [],
    }
    assert client.post("/v1/decisions", json=body).status_code == 401
    assert client.post("/v1/decisions", json=body, headers=headers).status_code == 200


def test_setup_runtime_helpers_and_toml_round_trip(tmp_path):
    setup = _load_module("scripts/setup_runtime.py")

    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"mchjong-test")
    expected = hashlib.sha256(b"mchjong-test").hexdigest()
    setup.verify_sha256(sample, expected)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        setup.verify_sha256(sample, "0" * 64)

    assert setup.libriichi_binary_names("win32") == ("riichi.dll", "libriichi.pyd")
    assert setup.libriichi_binary_names("linux") == ("libriichi.so", "libriichi.so")
    assert setup.libriichi_binary_names("darwin") == ("libriichi.dylib", "libriichi.so")

    toml_text = setup.render_adapter_toml(
        mortal_checkout=tmp_path / "Mortal",
        model_4p=tmp_path / "akagi4" / "mortal.pth",
        libriichi_4p_path=tmp_path / "libriichi4",
        sanma_runtime=tmp_path / "akagi3",
    )
    cfg_path = tmp_path / "generated.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    loaded = load_config(cfg_path)
    assert [bot.id for bot in loaded.bots] == ["mortal-4p", "mortal-3p"]


def test_default_config_path_discovers_adjacent_or_cwd_toml(monkeypatch, tmp_path):
    cwd_dir = tmp_path / "cwd"
    exe_dir = tmp_path / "exe"
    cwd_dir.mkdir()
    exe_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert default_config_path() is None

    cwd_cfg = cwd_dir / "adapter.toml"
    cwd_cfg.write_text('[[bots]]\nid = "a"\nkind = "mjai-subprocess"\nplayer_count = 4\ncommand = ["echo"]\n')
    assert default_config_path() == cwd_cfg
    parsed = parse_args([])
    assert parsed.config == cwd_cfg

    exe_cfg = exe_dir / "adapter.toml"
    exe_cfg.write_text('[[bots]]\nid = "b"\nkind = "mjai-subprocess"\nplayer_count = 4\ncommand = ["echo"]\n')
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "mchjong-mortal-adapter.exe"))
    assert default_config_path() == exe_cfg


def test_build_standalone_pyinstaller_args_excludes_torch(tmp_path):
    build_mod = _load_module("scripts/build_standalone.py")

    args = build_mod.pyinstaller_args(dist_dir=tmp_path / "dist", work_dir=tmp_path / "work")
    assert "--onedir" in args
    assert "onnxruntime.datasets" in args
    assert "--collect-all" not in args
    assert "torch" in args
    assert args[-1].endswith("entrypoint.py")


SUBPROCESS_CONFIG = '\n[[bots]]\nid = "x"\nkind = "mjai-subprocess"\nplayer_count = 4\ncommand = ["python", "bot.py"]\n'


def test_subprocess_default_cwd_and_bare_executable(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "adapter.toml"
    config.write_text(SUBPROCESS_CONFIG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    bot, = load_config(config).bots
    assert bot.cwd == config_dir.resolve()
    assert instantiate_bots([bot])[0].backend.command == ("python", "bot.py")


def test_config_rejects_nonpositive_or_nonfinite_bounds(tmp_path):
    config = tmp_path / "adapter.toml"
    for value in ("+inf", "nan", "-inf", "0", "-1"):
        config.write_text(f"[server]\nsession_ttl_seconds = {value}\n" + SUBPROCESS_CONFIG, encoding="utf-8")
        with pytest.raises(ValueError, match="session_ttl_seconds.*finite and positive"):
            load_config(config)
        config.write_text(SUBPROCESS_CONFIG + f"timeout_seconds = {value}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="timeout_seconds.*finite and positive"):
            load_config(config)


def test_token_is_checked_at_config_and_cli_startup(tmp_path, monkeypatch):
    from mchjong_mortal_adapter import cli

    config = tmp_path / "adapter.toml"
    for token in ("", " ", "secret token", "sëcret", "bad=token"):
        monkeypatch.delenv("MCHJONG_ADAPTER_AUTH_TOKEN", raising=False)
        config.write_text(f"[server]\nauth_token = {json.dumps(token)}\n" + SUBPROCESS_CONFIG, encoding="utf-8")
        with pytest.raises(ValueError, match="nonempty ASCII bearer token"):
            load_config(config)
        monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(config), "--auth-token", token])
        with pytest.raises(SystemExit, match="nonempty ASCII bearer token"):
            cli.main()
        monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(config)])
        monkeypatch.setenv("MCHJONG_ADAPTER_AUTH_TOKEN", token)
        with pytest.raises(SystemExit, match="nonempty ASCII bearer token"):
            cli.main()


def test_malformed_bearer_credentials_have_uniform_challenge():
    client = TestClient(create_app(DecisionService({}), auth_token="secret"))
    for authorization in (None, b"Basic secret", b"Bearer", b"Bearer  secret", b"Bearer s\xebcret"):
        headers = [] if authorization is None else [(b"authorization", authorization)]
        response = client.get("/v1/bots", headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert response.json() == {"detail": "unauthorized"}


def test_setup_runtime_rerun_preserves_existing_files_and_force_replaces(tmp_path, monkeypatch, capsys):
    setup = _load_module("scripts/setup_runtime.py")
    config = tmp_path / "adapter.toml"
    config.write_text("user config", encoding="utf-8")
    runtime = tmp_path / "runtime"
    extracted = runtime / "akagi3"
    extracted.mkdir(parents=True)
    original = extracted / "user-file.txt"
    original.write_text("keep me", encoding="utf-8")
    calls = []

    def download(url, destination, expected):
        calls.append(url)
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("model.py", "# test runtime")

    argv = ["setup", "--mode", "3p", "--runtime-dir", str(runtime), "--config-out", str(config)]
    monkeypatch.setattr(setup, "_download_verified", download)
    monkeypatch.setattr(sys, "argv", argv)
    setup.main()
    assert config.read_text(encoding="utf-8") == "user config"
    assert original.read_text(encoding="utf-8") == "keep me"
    assert calls == []

    config.unlink()
    setup.main()
    assert load_config(config).bots[0].runtime_path == extracted
    assert original.read_text(encoding="utf-8") == "keep me"
    assert calls == []

    monkeypatch.setattr(sys, "argv", [*argv, "--force"])
    setup.main()
    assert calls == [setup.RELEASE_3P_URL]
    assert not original.exists()
    assert (extracted / "model.py").read_text(encoding="utf-8") == "# test runtime"
    assert load_config(config).bots[0].kind == "akagi-3p"
    assert "uv run --extra torch mchjong-mortal-adapter" in capsys.readouterr().out
    assert setup.launch_command(config, requires_torch=False).startswith("uv run mchjong-mortal-adapter")


def test_force_extract_bad_zip_preserves_existing_runtime(tmp_path):
    setup = _load_module("scripts/setup_runtime.py")
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"broken zip")
    target = tmp_path / "akagi3"
    target.mkdir()
    existing = target / "model.py"
    existing.write_text("original", encoding="utf-8")
    with pytest.raises(zipfile.BadZipFile):
        setup._extract_archive(archive, target, force=True)
    assert existing.read_text(encoding="utf-8") == "original"


def test_unsafe_bundle_name_and_parent_cleanup_checks(tmp_path, monkeypatch):
    build = _load_module("scripts/build_standalone.py")
    deleted = []
    monkeypatch.setattr(build.shutil, "rmtree", deleted.append)
    for name in ("", ".", "..", "a..b", "../escape", r"..\escape", r"C:drive", "/root", "a/b", "CON"):
        with pytest.raises(ValueError, match="safe filename"):
            build._prepare_bundle_dir(tmp_path.resolve(), name)
    assert deleted == []

    output = tmp_path / "output"
    output.mkdir()
    target = output / "adapter"
    target.mkdir()
    original_resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs: tmp_path if self == target else original_resolve(self, *args, **kwargs))
    with pytest.raises(ValueError, match="direct, non-symlink child"):
        build._prepare_bundle_dir(output, "adapter")
    assert deleted == []
    monkeypatch.setattr(Path, "resolve", original_resolve)
    assert build._prepare_bundle_dir(output.resolve(), "adapter") == target.resolve()
    assert deleted == [target.resolve()]


def test_create_archive_rejects_models_and_allows_runtime_libraries(tmp_path, monkeypatch):
    build = _load_module("scripts/build_standalone.py")
    for forbidden in ("net.onnx", "net.PTH", "policy.pt", "libriichi3p.pyd", "liblibriichi.so",
                      "mortal-v5", "extra.so", "disguised.data", "runtime-cache.zip"):
        root = tmp_path / f"bad-{forbidden}"
        runtime = root / "runtime"
        runtime.mkdir(parents=True)
        (runtime / forbidden).write_bytes(b"\x7fELF" if forbidden == "disguised.data" else b"test")
        with pytest.raises(ValueError, match="standalone archive"):
            build._create_archive(root, tmp_path / "release")
        assert not list(tmp_path.glob("release*"))

    runtime_libraries = {
        "win32": (
            "_internal/onnxruntime/capi/onnxruntime.dll",
            "_internal/numpy/_core/_multiarray_umath.pyd",
        ),
        "linux": (
            "_internal/libpython3.11.so.1.0",
            "_internal/libonnxruntime.so.1.32.0",
            "_internal/onnxruntime/capi/onnxruntime_pybind11_state.cpython-311-aarch64-linux-gnu.so",
            "_internal/numpy.libs/libgfortran-daac5196-038a5e3c.so.5.0.0",
        ),
        "darwin": (
            "_internal/libpython3.11.dylib",
            "_internal/libonnxruntime.1.20.1.dylib",
            "_internal/onnxruntime/capi/libonnxruntime.1.20.1.dylib",
            "_internal/numpy/.dylibs/libscipy_openblas64_.dylib",
            "_internal/numpy/.dylibs/libgcc_s.1.1.dylib",
        ),
    }
    for platform, extension in (("win32", ".zip"), ("linux", ".tar.gz"), ("darwin", ".tar.gz")):
        root = tmp_path / f"ok-{platform}" / "adapter"
        filenames = (
            "adapter.exe" if platform == "win32" else "adapter",
            "LICENSE",
            *runtime_libraries[platform],
            *(f"{build.BUNDLED_MODELS_PATH}/{name}" for name in build.BUNDLED_MODEL_FILES),
        )
        for filename in filenames:
            file = root / filename
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"test")
        monkeypatch.setattr(build.sys, "platform", platform)
        archive = build._create_archive(root, tmp_path / f"release-{platform}")
        assert archive.name == f"release-{platform}{extension}"
        build.verify_archive(archive, "adapter")
        extra_model = root / build.BUNDLED_MODELS_PATH / "extra.onnx"
        extra_model.write_bytes(b"test")
        with pytest.raises(ValueError, match="forbidden artifact"):
            build._create_archive(root, tmp_path / f"release-{platform}")
        extra_model.unlink()
        sample = root / "_internal" / "onnxruntime" / "datasets" / "sigmoid.onnx"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(b"sample")
        with pytest.raises(ValueError, match="forbidden artifact"):
            build._create_archive(root, tmp_path / f"release-{platform}")
        if platform == "win32":
            with zipfile.ZipFile(archive, "a") as handle:
                handle.write(sample, "adapter/_internal/onnxruntime/datasets/sigmoid.onnx")
        else:
            with tarfile.open(archive, "w:gz") as handle:
                handle.add(sample, arcname="adapter/_internal/onnxruntime/datasets/sigmoid.onnx")
        with pytest.raises(ValueError, match="forbidden artifact"):
            build.verify_archive(archive, "adapter")
        sample.unlink()
        native_name = "unrelated.1.dylib" if platform == "darwin" else "unrelated.so"
        native = root / "_internal" / "onnxruntime" / "capi" / native_name
        native.parent.mkdir(parents=True, exist_ok=True)
        native.touch()
        with pytest.raises(ValueError, match="unrecognized native library"):
            build._create_archive(root, tmp_path / f"release-{platform}")
        native.unlink()
        if platform == "darwin":
            (root / "disguised.data").write_bytes(b"\xca\xfe\xba\xbe")
            with pytest.raises(ValueError, match="unrecognized native library"):
                build._create_archive(root, tmp_path / f"release-{platform}")


def test_installer_scripts_syntax_and_lf_endings():
    root = Path(__file__).resolve().parent.parent
    repo = b"SkyEye-FAST/mchjong-mortal-adapter"
    shell = (root / "install.sh").read_bytes()
    assert b"\r" not in shell
    assert all(value in shell for value in (repo, b"linux-x64", b"macos-arm64"))
    assert b"linux-arm64" not in shell
    powershell = root / "install.ps1"
    script = powershell.read_bytes()
    assert repo in script and b"windows-x64" in script
    for executable in filter(None, (shutil.which("pwsh"), shutil.which("powershell"))):
        parse = (
            "$errors = $null; $null = [System.Management.Automation.Language.Parser]::ParseFile("
            "'install.ps1', [ref]$null, [ref]$errors); "
            "if ($errors) { $errors | Write-Output; exit 1 }"
        )
        result = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", parse],
            cwd=root, capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0 and not result.stdout and not result.stderr, result
