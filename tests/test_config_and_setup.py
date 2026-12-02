import ast
import gzip
import hashlib
import importlib.util
import json
import os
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
    assert b4.presets == ("TENHOU_4",)
    assert b3.name == "Mortal 3P"
    assert b3.runtime_path == (tmp_path / "akagi3").resolve()
    assert b3.presets == ("TENHOU_3",)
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


def test_colab_notebook_json_and_python_syntax():
    nb_path = Path(__file__).resolve().parent.parent / "training" / "colab_sanma_v5_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) >= 6
    for index, cell in enumerate(code_cells):
        source_lines = cell["source"]
        code = "".join(
            line for line in source_lines
            if not line.lstrip().startswith(("!", "%"))
        )
        assert code.strip(), f"empty code cell {index}"
        compile(code, f"colab_sanma_v5_train.ipynb#cell-{index}", "exec")


def test_colab_grp_resumes_partial_checkpoint_and_skips_verified_completion(tmp_path):
    nb_file = Path(__file__).resolve().parent.parent / "training" / "colab_sanma_v5_train.ipynb"
    cells = json.loads(nb_file.read_text(encoding="utf-8"))["cells"]
    config = ast.parse("".join(cells[4]["source"]))
    config.body = [node for node in config.body if isinstance(node, ast.FunctionDef) and node.name in {"grp_progress", "grp_completion"}]
    grp, marker = tmp_path / "grp.pth", tmp_path / "complete.json"
    identity = {"id": "pinned", "stage": "grp", "manifest_sha256": "corpus"}
    calls = []

    def save_progress(steps, run=identity):
        grp.write_text(json.dumps({"steps": steps, "run": run}), encoding="utf-8")

    def train(command, cwd, env):
        assert command == [sys.executable, "train_grp.py"]
        assert cwd == tmp_path and env["MORTAL_CFG"] == str(tmp_path / "config.toml")
        calls.append(json.loads(grp.read_text(encoding="utf-8"))["steps"])
        save_progress(5)

    scope = {
        "json": json, "os": os, "sys": sys,
        "GRP_DIR": tmp_path, "GRP_FILE": grp, "GRP_DONE": marker, "GRP_STEPS": 5,
        "MANIFEST_SHA": "corpus", "UPSTREAM_SHA": "pinned", "MORTAL_DIR": tmp_path,
        "CFG_PATH": tmp_path / "config.toml", "run": train,
        "write_mortal_config": lambda *args: None,
        "load_torch": lambda path: json.loads(path.read_text(encoding="utf-8")),
        "write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
        "file_digest": lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    exec(compile(config, "grp-config", "exec"), scope)
    training = compile("".join(cells[5]["source"]), "grp-train", "exec")
    save_progress(2)
    marker.write_text(json.dumps({"manifest_sha256": "corpus", "steps": 5, "checkpoint_sha256": "stale"}), encoding="utf-8")
    assert scope["grp_completion"]() is None
    exec(training, scope)
    expected = {"manifest_sha256": "corpus", "steps": 5, "checkpoint_sha256": hashlib.sha256(grp.read_bytes()).hexdigest()}
    assert json.loads(marker.read_text(encoding="utf-8")) == expected
    assert scope["grp_completion"]() == expected
    exec(training, scope)
    assert calls == [2]
    save_progress(5, {**identity, "manifest_sha256": "another-corpus"})
    with pytest.raises(RuntimeError, match="GRP checkpoint does not match the corpus"):
        exec(training, scope)


def test_tenhou_xml_to_sanma_mjai_conversion():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")

    assert conv.tile_to_mjai(16) == "5mr"
    assert conv.tile_to_mjai(52) == "5pr"
    assert conv.tile_to_mjai(88) == "5sr"
    assert conv.tile_to_mjai(123) == "N"

    # Encode melds: nuki (N=123), pon (1p=36,37,38 called=37 from shimocha), kakan (1p+39), ankan (1m), daiminkan (9m)
    m_nuki = (123 << 8) | (1 << 5)
    assert conv.decode_sanma_meld(1, m_nuki) == {"type": "nukidora", "actor": 1, "pai": "N"}
    m_pon = (1 << 0) | (1 << 3) | (3 << 5) | ((9 * 3 + 1) << 9)
    assert conv.decode_sanma_meld(0, m_pon, 1) == {
        "type": "pon", "actor": 0, "target": 1, "pai": "1p", "consumed": ["1p", "1p"],
    }
    m_kakan = (1 << 0) | (1 << 4) | (3 << 5) | ((9 * 3 + 1) << 9)
    assert conv.decode_sanma_meld(0, m_kakan) == {
        "type": "kakan", "actor": 0, "pai": "1p", "consumed": ["1p", "1p", "1p"],
    }
    m_ankan = 0 << 8
    assert conv.decode_sanma_meld(2, m_ankan) == {
        "type": "ankan", "actor": 2, "consumed": ["1m", "1m", "1m", "1m"],
    }
    m_daiminkan = (1 << 0) | (35 << 8)
    assert conv.decode_sanma_meld(0, m_daiminkan, 1) == {
        "type": "daiminkan", "actor": 0, "target": 1, "pai": "9m", "consumed": ["9m", "9m", "9m"],
    }

    xml_sample = """<mjloggm ver="2.3">
      <GO type="185"/>
      <UN n0="P0" n1="P1" n2="P2"/>
      <INIT seed="4,1,2,0,0,108" ten="330,350,350,0" oya="0"
            hai0="0,4,8,12,16,20,24,28,32,36,40,44,48"
            hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"
            hai2="2,6,10,14,18,22,26,30,34,38,42,46,50"/>
      <T52/><D52/><U53/><E54/><V123/><N who="2" m="31520"/><V55/><F55/>
      <REACH who="0" step="1"/><D0/><REACH who="0" step="2"/><DORA hai="112"/>
      <AGARI who="1" fromWho="0" sc="320,-40,350,70,350,0,0,0" doraHaiUra="116"/>
      <AGARI who="2" fromWho="0" sc="280,-40,420,0,350,40,0,0"/>
      <INIT seed="5,0,0,0,0,108" ten="240,420,390,0" oya="1"
            hai0="0,4,8,12,16,20,24,28,32,36,40,44,48"
            hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"
            hai2="2,6,10,14,18,22,26,30,34,38,42,46,50"/>
      <RYUUKYOKU sc="240,10,420,-10,390,0,0,0" owari="250,-25,410,36,390,-11,0,0"/>
    </mjloggm>"""
    events = conv.convert_xml_to_mjai(xml_sample)
    assert events[0] == {"type": "start_game", "names": ["P0", "P1", "P2"]}
    assert events[1]["bakaze"] == "S" and events[1]["kyoku"] == 1
    assert events[1]["honba"] == 1 and events[1]["kyotaku"] == 2
    assert any(ev == {"type": "dahai", "actor": 0, "pai": "5pr", "tsumogiri": True} for ev in events)
    assert any(ev == {"type": "dahai", "actor": 1, "pai": "5p", "tsumogiri": False} for ev in events)
    assert events.count({"type": "end_kyoku"}) == 2
    assert any(ev.get("type") == "hora" and ev.get("ura_markers") == ["W"] for ev in events)
    assert [ev["type"] for ev in events[10:14]] == ["dora", "reach", "dahai", "reach_accepted"]
    assert events[-1] == {"type": "end_game"}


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

    for platform, extension in (("win32", ".zip"), ("linux", ".tar.gz")):
        root = tmp_path / f"ok-{platform}" / "adapter"
        for filename in ("adapter.exe" if platform == "win32" else "adapter", "_internal/onnxruntime/capi/onnxruntime.dll",
                         "_internal/numpy/_core/_multiarray_umath.pyd", "_internal/libpython3.11.so.1.0", "LICENSE",
                         "models/riichi/riichi-3p.onnx", "models/riichi/riichi-3p.json",
                         "models/riichi/riichi-4p.onnx", "models/riichi/riichi-4p.json",
                         "models/riichi/LICENSE", "models/riichi/NOTICE"):
            file = root / filename
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"test")
        monkeypatch.setattr(build.sys, "platform", platform)
        archive = build._create_archive(root, tmp_path / f"release-{platform}")
        assert archive.name == f"release-{platform}{extension}"
        build.verify_archive(archive, "adapter")
        extra_model = root / "models" / "riichi" / "extra.onnx"
        extra_model.write_bytes(b"test")
        with pytest.raises(ValueError, match="forbidden artifact"):
            build._create_archive(root, tmp_path / f"release-{platform}")
        extra_model.unlink()
        sample = root / "_internal" / "onnxruntime" / "datasets" / "sigmoid.onnx"
        sample.parent.mkdir()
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
        (root / "_internal" / "onnxruntime" / "capi" / "unrelated.so").touch()
        with pytest.raises(ValueError, match="unrecognized native library"):
            build._create_archive(root, tmp_path / f"release-{platform}")


INIT_HANDS = (
    'hai0="0,32,36,40,44,48,52,56,60,64,68,72,76" '
    'hai1="1,33,37,41,45,49,53,57,61,65,69,73,77" '
    'hai2="2,34,38,42,46,50,54,58,62,66,70,74,78" hai3=""'
)


def tenhou_game(body, *, rules=185, seed="0,0,0,0,0,108", scores="350,350,350,0", dealer=0):
    return (f'<mjloggm><GO type="{rules}"/><UN n0="A" n1="B" n2="C" n3=""/>'
            f'<INIT seed="{seed}" ten="{scores}" oya="{dealer}" {INIT_HANDS}/>{body}</mjloggm>')


BANKRUPTCY = '<T79/><D79/><AGARI who="1" fromWho="0" sc="350,-480,350,480,350,0,0,0"/>'


def test_tenhou_rejects_wrong_rules_or_incomplete_history():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    cases = [
        (tenhou_game("<T79/><D79/>"), "missing final"),
        (tenhou_game('<RYUUKYOKU sc="350,0,350,0,350,0,0,0"/>'), "no owari or terminal"),
        (tenhou_game(BANKRUPTCY, rules=169), "GO type"),
        (tenhou_game(BANKRUPTCY, rules=187), "GO type"),
        (tenhou_game(BANKRUPTCY).replace('n3=""', 'n3="D"'), "fourth seat"),
        (tenhou_game('<T79/><D79/><N who="1" m="4"/>' + BANKRUPTCY), "chi is unsupported"),
        (tenhou_game(BANKRUPTCY, seed="3,0,0,0,0,108"), "sanma round index"),
        (tenhou_game(BANKRUPTCY, dealer=3), "inactive Tenhou seat"),
        (tenhou_game('<T79/><D79/><W80/>' + BANKRUPTCY), "unsupported Tenhou event"),
    ]
    for xml, error in cases:
        with pytest.raises(ValueError, match=error):
            conv.convert_xml_to_mjai(xml)


def test_tenhou_bankruptcy_and_open_meld_source_seat_and_physical_tile():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    events = conv.convert_xml_to_mjai(tenhou_game(BANKRUPTCY))
    assert events[-3:] == [
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-48000, 48000, 0]},
        {"type": "end_kyoku"}, {"type": "end_game"},
    ]
    m_pon = 2 | (1 << 3) | (3 << 5) | ((9 * 3 + 1) << 9)
    valid = f'<T37/><D37/><N who="2" m="{m_pon}"/>'
    assert conv.convert_xml_to_mjai(tenhou_game(valid + BANKRUPTCY))[4] == {
        "type": "pon", "actor": 2, "target": 0, "pai": "1p", "consumed": ["1p", "1p"],
    }
    with pytest.raises(ValueError, match="tile does not match"):
        conv.convert_xml_to_mjai(tenhou_game(valid.replace("D37", "D36") + BANKRUPTCY))
    with pytest.raises(ValueError, match="target does not match"):
        conv.convert_xml_to_mjai(tenhou_game(valid.replace("D37", "E37") + BANKRUPTCY))


def test_tenhou_added_kan_matches_original_pon_source_and_delayed_dora():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    events = '<E130/><N who="2" m="49707"/><F79/><V129/><N who="2" m="49715"/><V85/><F85/><DORA hai="53"/>'
    converted = conv.convert_xml_to_mjai(tenhou_game(events + BANKRUPTCY))
    assert converted[3] == {"type": "pon", "actor": 2, "target": 1, "pai": "F", "consumed": ["F"] * 2}
    assert converted[6] == {"type": "kakan", "actor": 2, "pai": "F", "consumed": ["F"] * 3}
    assert converted[8:10] == [{"type": "dora", "dora_marker": "5p"},
                              {"type": "dahai", "actor": 2, "pai": "4s", "tsumogiri": True}]
    with pytest.raises(ValueError, match="kakan does not match"):
        conv.convert_xml_to_mjai(tenhou_game(events.replace('m="49715"', 'm="49714"') + BANKRUPTCY))


def test_final_draw_reconciles_owari_and_riichi_stick():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    for settlement in ("460,26.0,290,-11.0,300,-15.0,0,0", "450,26.0,290,-11.0,300,-15.0,0,0"):
        body = ('<U79/><REACH who="1" step="1"/><E79/><REACH who="1" step="2" ten="430,300,310,0"/>'
                f'<RYUUKYOKU ba="0,1" sc="430,20,300,-10,310,-10,0,0" hai0="{INIT_HANDS.split(chr(34))[1]}" owari="{settlement}"/>')
        game = tenhou_game(body, seed="6,0,0,0,0,108", scores="430,310,310,0", dealer=1)
        events = conv.convert_xml_to_mjai(game)
        assert events[1]["bakaze"] == "S" and events[1]["kyoku"] == 3 and events[1]["oya"] == 1
        assert events[-3:] == [{"type": "ryukyoku", "deltas": [3000, -1000, -1000]}, {"type": "end_kyoku"}, {"type": "end_game"}]
        with pytest.raises(ValueError, match="owari scores.*disagree"):
            conv.convert_xml_to_mjai(game.replace(settlement, "470,27,290,-11,300,-16,0,0"))


def test_xml_gzip_fetch_parity_unique_paths_and_manifest(tmp_path, monkeypatch, capsys):
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    first, second = tenhou_game(BANKRUPTCY), tenhou_game(BANKRUPTCY).replace('n1="B"', 'n1="B2"')
    raw, out = tmp_path / "raw", tmp_path / "dataset"
    for dirname in ("a", "b"):
        (raw / dirname).mkdir(parents=True)
    xml = raw / "a" / "game.xml"
    xml.write_text(first, encoding="utf-8")
    (raw / "b" / "game.xml.gz").write_bytes(gzip.compress(second.encode()))
    conv.convert_raw_logs(raw, out, workers=2)
    outputs = sorted(out.glob("*.json.gz"))
    assert len(outputs) == 2 and outputs[0].name != outputs[1].name
    expected = sorted([conv.convert_xml_to_mjai(first), conv.convert_xml_to_mjai(second)], key=lambda ev: ev[0]["names"])
    assert sorted([[json.loads(line) for line in gzip.decompress(p.read_bytes()).splitlines()] for p in outputs],
                  key=lambda ev: ev[0]["names"]) == expected
    gid = "2021052315gm-00b9-0000-8eed03eb"
    target = out / f"{gid}.json.gz"
    target.write_bytes(b"partial")
    monkeypatch.setattr(conv, "collect_phoenix_sanma_ids", lambda _: [gid])
    monkeypatch.setattr(conv, "_http_get_bytes", lambda _: gzip.compress(first.encode()))
    with pytest.raises(ValueError, match="requested=2 discovered=1 collected=1 failed=0 missing=1"):
        conv.fetch_and_convert_phoenix(2, out, workers=2)
    assert [json.loads(line) for line in gzip.decompress(target.read_bytes()).splitlines()] == expected[0]
    assert set(conv.dataset_manifest(out)) == {gid, conv.game_id_for_path(raw / "b" / "game.xml.gz", raw)}
    assert not list(out.glob("*.tmp"))
    (raw / "unsupported.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported raw format.*unsupported.json"):
        conv.convert_raw_logs(raw, out, workers=2)
    monkeypatch.setattr(conv, "_http_get_bytes", lambda _: b"bad XML")
    target.unlink()
    with pytest.raises(ValueError, match=gid):
        conv.fetch_and_convert_phoenix(1, out, workers=2)
    assert f"Phoenix game {gid} failed" in capsys.readouterr().out
    assert not target.exists()


def test_invalid_staged_gzip_preserves_last_valid_game(tmp_path, monkeypatch):
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    destination = tmp_path / "game.json.gz"
    events = conv.convert_xml_to_mjai(tenhou_game(BANKRUPTCY))
    conv.write_mjai_gz(events, destination)
    original = destination.read_bytes()
    monkeypatch.setattr(conv.gzip, "compress", lambda *args, **kwargs: b"truncated")
    with pytest.raises(gzip.BadGzipFile):
        conv.write_mjai_gz(events, destination)
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


def test_split_deduplicates_and_keeps_games_disjoint():
    conv = _load_module("training/tenhou_xml_to_sanma_mjai.py")
    ids = [f"game-{i}" for i in range(20)]
    train, val = conv.split_game_ids([*ids, ids[0]])
    assert len(train) == 18 and len(val) == 2
    assert set(train).isdisjoint(val)
    assert set(train + val) == set(ids)
    assert (train, val) == conv.split_game_ids(reversed(ids))
    with pytest.raises(ValueError, match="two unique games"):
        conv.split_game_ids(["duplicate", "duplicate"])
