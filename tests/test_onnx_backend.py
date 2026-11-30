import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from mchjong_mortal_adapter.backends import OnnxFourPlayerBackend, OnnxSanmaV5Backend, OnnxThreePlayerBackend
from mchjong_mortal_adapter.config import instantiate_bots, load_config
from mchjong_mortal_adapter.onnx_engine import OnnxMortalEngine, dueling_q_values


def test_dueling_q_values_4p_and_3p():
    raw4 = np.array([
        [10.0, *([0.0] * 45), 2.0],
        [5.0, 3.0, *([0.0] * 45)],
    ], dtype=np.float32)
    masks4 = [
        np.array([True, *([False] * 44), True]),
        np.array([True, False, True, *([False] * 43)]),
    ]
    actions, q_out, masks_recv, is_greedy = dueling_q_values(raw4, masks4)
    assert actions == [45, 0]
    assert is_greedy == [True, True]
    assert len(q_out[0]) == 46 and len(masks_recv[0]) == 46
    # First row: valid a = [0.0, 2.0], mean = 1.0 -> q[0]=9.0, q[45]=11.0
    assert math.isclose(q_out[0][0], 9.0, rel_tol=1e-5)
    assert math.isclose(q_out[0][45], 11.0, rel_tol=1e-5)
    assert q_out[0][1] == float("-inf")

    raw3 = np.zeros((1, 45), dtype=np.float32)
    raw3[0, 0] = 1.0
    raw3[0, 1 + 43] = 4.0
    mask3 = [np.array([True, *([False] * 42), True])]
    actions3, q3, _, _ = dueling_q_values(raw3, mask3)
    assert actions3 == [43]
    assert math.isclose(q3[0][43], 3.0, rel_tol=1e-5)


def test_onnx_4p_and_3p_backends_with_mocked_runtime(monkeypatch, tmp_path):
    model4 = tmp_path / "mortal4.onnx"
    model3 = tmp_path / "mortal3.onnx"
    model4.touch()
    model3.touch()
    lib4 = tmp_path / "lib4"
    lib3 = tmp_path / "lib3"
    lib4.mkdir()
    lib3.mkdir()

    sessions = []

    class FakeSessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = path
            self.providers = providers
            sessions.append(self)
            self.is_4p = "mortal4" in path

        def get_inputs(self):
            ch = 1012 if self.is_4p else 775
            return [SimpleNamespace(name="obs", shape=["batch", ch, 34])]

        def get_outputs(self):
            out = 47 if self.is_4p else 45
            return [SimpleNamespace(name="va", shape=["batch", out])]

        def run(self, output_names, feeds):
            arr = feeds["obs"]
            cols = 47 if self.is_4p else 45
            out = np.zeros((arr.shape[0], cols), dtype=np.float32)
            out[:, 1] = 1.5
            return [out]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Mock 4p libriichi
    ext4 = ModuleType("libriichi")
    ext4.__file__ = str(lib4 / "libriichi.pyd")
    consts4 = ModuleType("libriichi.consts")
    consts4.ACTION_SPACE = 46

    class FakeBot4:
        def __init__(self, engine, seat):
            self.engine = engine
            self.seat = seat
            self.events = []

        def react(self, line, can_act=True):
            self.events.append((line, can_act))
            if not can_act:
                return None
            if '"type":"reach"' in line:
                return '{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}'
            return '{"type":"reach","actor":0}'

    mjai4 = ModuleType("libriichi.mjai")
    mjai4.Bot = FakeBot4
    monkeypatch.setitem(sys.modules, "libriichi", ext4)
    monkeypatch.setitem(sys.modules, "libriichi.consts", consts4)
    monkeypatch.setitem(sys.modules, "libriichi.mjai", mjai4)

    backend4 = OnnxFourPlayerBackend(model4, lib4, name="onnx-4p")
    bot4 = backend4.new_bot(0)
    assert isinstance(bot4.engine, OnnxMortalEngine)
    actions, _, _, _ = bot4.engine.react_batch(
        [np.zeros((1012, 34), dtype=np.float32)],
        [np.array([True] + [False] * 45)],
    )
    assert actions == [0]
    resp4 = backend4.react(bot4, {"type": "tsumo", "actor": 0, "pai": "1m"}, True)
    assert resp4 == {"type": "reach", "actor": 0}
    reach_discard, pending = backend4.resolve_reach(bot4, resp4, 0)
    assert reach_discard["type"] == "dahai" and pending is True

    # Mock 3p libriichi3p
    ext3 = ModuleType("libriichi3p")
    ext3.__file__ = str(lib3 / "libriichi3p.pyd")
    consts3 = ModuleType("libriichi3p.consts")
    consts3.ACTION_SPACE = 44
    consts3.obs_shape = lambda version: (775, 34)

    class FakeBot3:
        def __init__(self, engine, seat):
            self.engine = engine
            self.seat = seat
            self.events = []

        def react(self, line, can_act=True):
            self.events.append((line, can_act))
            return '{"type":"nukidora","actor":0,"pai":"N"}' if can_act else None

    mjai3 = ModuleType("libriichi3p.mjai")
    mjai3.Bot = FakeBot3
    monkeypatch.setitem(sys.modules, "libriichi3p", ext3)
    monkeypatch.setitem(sys.modules, "libriichi3p.consts", consts3)
    monkeypatch.setitem(sys.modules, "libriichi3p.mjai", mjai3)

    backend3 = OnnxThreePlayerBackend(model3, lib3, name="onnx-3p")
    bot3 = backend3.new_bot(0)
    resp3 = backend3.react(bot3, {"type": "kita", "actor": 0}, True)
    assert '"type":"nukidora"' in bot3.events[0][0]
    assert resp3 == {"type": "kita", "actor": 0}

    # Test config.py parsing & instantiation for ONNX kinds
    cfg_file = tmp_path / "onnx.toml"
    cfg_file.write_text(
        """
[[bots]]
id = "onnx-4p"
kind = "mortal-4p-onnx"
model_path = "mortal4.onnx"
libriichi_path = "lib4"

[[bots]]
id = "onnx-3p"
kind = "akagi-3p-onnx"
model_path = "mortal3.onnx"
libriichi_path = "lib3"
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    registered = instantiate_bots(cfg.bots)
    assert [bot.id for bot in registered] == ["onnx-4p", "onnx-3p"]
    assert all(isinstance(bot.backend.engine, OnnxMortalEngine) for bot in registered)


def test_onnx_sanma_v5_backend_native_3seat_and_config(monkeypatch, tmp_path):
    model_v5 = tmp_path / "mortal3_v5.onnx"
    model_v5.touch()
    lib_sanma = tmp_path / "lib_sanma"
    lib_sanma.mkdir()

    class FakeSessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    class FakeSessionV5:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = path

        def get_inputs(self):
            return [SimpleNamespace(name="obs", shape=["batch", 780, 34])]

        def get_outputs(self):
            return [SimpleNamespace(name="va", shape=["batch", 45])]

        def run(self, output_names, feeds):
            arr = feeds["obs"]
            assert arr.shape[1:] == (780, 34)
            out = np.zeros((arr.shape[0], 45), dtype=np.float32)
            out[:, 1] = 2.0
            return [out]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.InferenceSession = FakeSessionV5
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    ext = ModuleType("libriichi_sanma")
    ext.__file__ = str(lib_sanma / "libriichi_sanma.pyd")
    consts = ModuleType("libriichi_sanma.consts")
    consts.ACTION_SPACE = 44
    consts.obs_shape = lambda version: (780, 34) if version == 5 else (1012, 34)

    class FakeSanmaBot:
        def __init__(self, engine, seat):
            self.engine = engine
            self.seat = seat
            self.events = []

        def react(self, line, can_act=True):
            self.events.append((line, can_act))
            return '{"type":"nukidora","actor":0,"pai":"N"}' if can_act else None

    mjai_mod = ModuleType("libriichi_sanma.mjai")
    mjai_mod.Bot = FakeSanmaBot
    monkeypatch.setitem(sys.modules, "libriichi_sanma", ext)
    monkeypatch.setitem(sys.modules, "libriichi_sanma.consts", consts)
    monkeypatch.setitem(sys.modules, "libriichi_sanma.mjai", mjai_mod)

    backend = OnnxSanmaV5Backend(model_v5, lib_sanma, name="sanma-v5")
    assert backend.version == 5
    bot = backend.new_bot(0)
    assert bot.engine.version == 5
    # Native 3-seat start_kyoku stays 3-slot (no 4-slot padding)
    assert backend.react(bot, {"type": "start_kyoku", "scores": [35000, 35000, 35000], "tehais": [["?"] * 13] * 3}, False) is None
    assert '"scores":[35000,35000,35000]' in bot.events[0][0]
    resp = backend.react(bot, {"type": "tsumo", "actor": 0, "pai": "N"}, True)
    assert resp == {"type": "nukidora", "actor": 0, "pai": "N"}

    cfg_file = tmp_path / "v5.toml"
    cfg_file.write_text(
        """
[[bots]]
id = "sanma-v5"
name = "Sanma V5"
kind = "mortal-3p-v5-onnx"
model_path = "mortal3_v5.onnx"
libriichi_path = "lib_sanma"
module_name = "libriichi_sanma"
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    registered = instantiate_bots(cfg.bots)
    assert len(registered) == 1
    assert registered[0].id == "sanma-v5"
    assert isinstance(registered[0].backend, OnnxSanmaV5Backend)
    assert registered[0].backend.engine.version == 5
