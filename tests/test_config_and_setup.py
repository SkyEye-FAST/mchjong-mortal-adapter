import hashlib
import importlib.util
import json
import sys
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


def _load_setup_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "setup_runtime.py"
    spec = importlib.util.spec_from_file_location("setup_runtime", path)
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
    setup = _load_setup_module()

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
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_standalone.py"
    spec = importlib.util.spec_from_file_location("build_standalone", path)
    assert spec is not None and spec.loader is not None
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)

    args = build_mod.pyinstaller_args(dist_dir=tmp_path / "dist", work_dir=tmp_path / "work")
    assert "--onedir" in args
    assert "onnxruntime" in args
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


def test_tenhou_xml_to_sanma_mjai_conversion():
    mod_path = Path(__file__).resolve().parent.parent / "training" / "tenhou_xml_to_sanma_mjai.py"
    spec = importlib.util.spec_from_file_location("tenhou_xml_to_sanma_mjai", mod_path)
    assert spec is not None and spec.loader is not None
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)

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
      <UN n0="P0" n1="P1" n2="P2"/>
      <INIT seed="4,1,2,0,0,108" ten="350,350,350,0" oya="0"
            hai0="0,4,8,12,16,20,24,28,32,36,40,44,48"
            hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"
            hai2="2,6,10,14,18,22,26,30,34,38,42,46,50"/>
      <T52/><D52/><U53/><E54/><V123/><N who="2" m="31520"/><V55/><F55/>
      <REACH who="0" step="1"/><D0/><REACH who="0" step="2"/><DORA hai="112"/>
      <AGARI who="1" fromWho="0" sc="350,-40,350,40,350,0,0,0" doraHaiUra="116"/>
      <AGARI who="2" fromWho="0" sc="310,-40,390,0,350,40,0,0"/>
      <INIT seed="5,0,0,0,0,108" ten="270,390,390,0" oya="1"
            hai0="0,4,8,12,16,20,24,28,32,36,40,44,48"
            hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"
            hai2="2,6,10,14,18,22,26,30,34,38,42,46,50"/>
      <RYUUKYOKU sc="270,10,390,-10,390,0,0,0"/>
    </mjloggm>"""
    events = conv.convert_xml_to_mjai(xml_sample)
    assert events[0] == {"type": "start_game", "names": ["P0", "P1", "P2"]}
    assert events[1]["bakaze"] == "S" and events[1]["kyoku"] == 1
    assert events[1]["honba"] == 1 and events[1]["kyotaku"] == 2
    assert any(ev == {"type": "dahai", "actor": 0, "pai": "5pr", "tsumogiri": True} for ev in events)
    assert any(ev == {"type": "dahai", "actor": 1, "pai": "5p", "tsumogiri": False} for ev in events)
    assert events.count({"type": "end_kyoku"}) == 2
    assert any(ev.get("type") == "hora" and ev.get("ura_markers") == ["W"] for ev in events)
    assert events[-1] == {"type": "end_game"}
