import importlib.util
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from mchjong_mortal_adapter import backends
from mchjong_mortal_adapter.backends import OnnxFourPlayerBackend, OnnxSanmaV5Backend, OnnxThreePlayerBackend
from mchjong_mortal_adapter.config import instantiate_bots, load_config
from mchjong_mortal_adapter.onnx_engine import OnnxMortalEngine, dueling_q_values


def test_bundled_models_run_with_example_config():
    example = Path(__file__).resolve().parent.parent / "adapter.example.toml"
    specs = {"mortal-3p-onnx": (775, 44), "mortal-4p-onnx": (1012, 46)}
    entries = load_config(example).bots
    assert {entry.kind for entry in entries} == specs.keys()
    for entry in entries:
        channels, action_count = specs[entry.kind]
        engine = OnnxMortalEngine(entry.model_path, action_space=action_count, obs_channels=channels, name=entry.id)
        observations = np.zeros((2, channels, 34), dtype=np.float32)
        legal = np.zeros((2, action_count), dtype=bool)
        legal[0, 0] = True
        legal[1, -1] = True
        actions, scores, _, _ = engine.react_batch(observations, legal)
        assert actions == [0, action_count - 1]
        assert np.isfinite(np.asarray(scores)[legal]).all()


def load_export_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("export_onnx", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_find_exact_platform_and_python_abi(tmp_path, monkeypatch):
    cases = [
        ("win32", "win-amd64", "AMD64", [".cp311-win_amd64.pyd", ".pyd"], "libriichi3p-3.11-win_amd64.pyd"),
        ("win32", "win-amd64", "AMD64", [".cp311-win_amd64.pyd", ".pyd"], "libriichi3p-3.11-x86_64-pc-windows-msvc.pyd"),
        ("linux", "linux-x86_64", "x86_64", [".cpython-311-x86_64-linux-gnu.so", ".so"], "libriichi3p.cpython-311-x86_64-linux-gnu.so"),
    ]
    for idx, (platform, tag, machine, suffixes, filename) in enumerate(cases):
        monkeypatch.setattr(backends.sys, "platform", platform)
        monkeypatch.setattr(backends.sysconfig, "get_platform", lambda t=tag: t)
        monkeypatch.setattr(backends.platform, "machine", lambda m=machine: m)
        monkeypatch.setattr(backends.importlib.machinery, "EXTENSION_SUFFIXES", suffixes)
        case_dir = tmp_path / f"case-{idx}"
        nested = case_dir / "libriichi"
        nested.mkdir(parents=True)
        expected = nested / filename
        expected.touch()
        (case_dir / f"libriichi3p{expected.suffix}").touch()
        wrong = nested / f"libriichi3p-3.10-{tag}{expected.suffix}"
        wrong.touch()
        assert backends._find_extension(case_dir, "libriichi3p") == expected
        assert backends._find_extension(expected, "libriichi3p") == expected
        with pytest.raises(ValueError, match="incompatible"):
            backends._find_extension(wrong, "libriichi3p")


def test_tagged_extension_loader_scopes_path_and_restores_failed_import(tmp_path, monkeypatch):
    for fail in (False, True):
        module_name = f"libriichi3p_test_{fail}"
        path = tmp_path / (module_name + backends.importlib.machinery.EXTENSION_SUFFIXES[0])
        path.touch()
        sentinel_child = ModuleType(f"{module_name}.consts")
        monkeypatch.setitem(sys.modules, module_name, None)
        monkeypatch.setitem(sys.modules, sentinel_child.__name__, sentinel_child)
        original_path = sys.path[:]

        class RecordingLoader:
            def __init__(self, name, filename):
                assert name == module_name and Path(filename) == path

            def create_module(self, spec):
                assert sys.path[0] == str(tmp_path)
                return ModuleType(spec.name)

            def exec_module(self, module):
                assert sys.modules[module.__name__] is module
                sys.modules[sentinel_child.__name__] = ModuleType(sentinel_child.__name__)
                if fail:
                    raise ImportError("bad native initializer")

        monkeypatch.setattr(backends.importlib.machinery, "ExtensionFileLoader", RecordingLoader)
        if fail:
            with pytest.raises(ImportError, match="bad native initializer"):
                backends.load_runtime_extension(tmp_path, module_name)
            assert sys.modules.get(module_name) is None
            assert sys.modules[sentinel_child.__name__] is sentinel_child
        else:
            extension = backends.load_runtime_extension(tmp_path, module_name)
            assert extension.__name__ == module_name
            assert Path(extension.__file__) == path
            assert sys.modules[module_name] is extension
        assert sys.path == original_path


def test_export_uses_sanma_alias_and_restores_existing_yonma_import(tmp_path, monkeypatch):
    export = load_export_script()
    for fail in (False, True):
        yonma, yonma_consts = ModuleType("libriichi"), ModuleType("libriichi.consts")
        sanma, sanma_consts = ModuleType(f"libriichi_sanma_test_{fail}"), ModuleType(f"libriichi_sanma_test_{fail}.consts")
        sanma_consts.ACTION_SPACE = 44
        monkeypatch.setitem(sys.modules, yonma.__name__, yonma)
        monkeypatch.setitem(sys.modules, yonma_consts.__name__, yonma_consts)

        def load(runtime, name, s=sanma, sc=sanma_consts):
            assert runtime == tmp_path and name == s.__name__
            sys.modules[name] = s
            sys.modules[sc.__name__] = sc
            return s

        monkeypatch.setattr(export, "load_runtime_extension", load)
        source = tmp_path / f"model_{fail}.py"
        source.write_text("from libriichi.consts import ACTION_SPACE\n" + ("raise RuntimeError('bad model')\n" if fail else ""), encoding="utf-8")
        original_path = sys.path[:]
        if fail:
            with pytest.raises(RuntimeError, match="bad model"):
                export._load_export_model(tmp_path, sanma.__name__, source)
        else:
            assert export._load_export_model(tmp_path, sanma.__name__, source).ACTION_SPACE == 44
        assert sys.path == original_path
        assert sys.modules[yonma.__name__] is yonma
        assert sys.modules[yonma_consts.__name__] is yonma_consts
        assert sanma.__name__ not in sys.modules
        assert sanma_consts.__name__ not in sys.modules


def test_onnx_rejects_invalid_model_shape(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    cases = [
        (["batch", 780], ["batch", 45], "input rank 3"),
        (["batch", 780, 34, 1], ["batch", 45], "input rank 3"),
        (["batch", 780, 34], ["batch", 45, 1], "output rank 2"),
        (["batch", 0, 34], ["batch", 45], "channels"),
        (["batch", 780, 36], ["batch", 45], "tile width"),
        (["batch", 780, 34], ["batch", 44], "output values"),
        ([0, 780, 34], [0, 45], "batch dimensions"),
        ([2, 780, 34], [3, 45], "batch dimensions"),
    ]
    for in_shape, out_shape, error in cases:
        session = SimpleNamespace(
            get_inputs=lambda s=in_shape: [SimpleNamespace(name="obs", shape=s)],
            get_outputs=lambda s=out_shape: [SimpleNamespace(name="va", shape=s)],
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=lambda *a, **kw: session))
        with pytest.raises(ValueError, match=error):
            OnnxMortalEngine(model, action_space=44, obs_channels=780, name="v5", version=5)


def test_onnx_export_only_replaces_existing_model_after_parity(tmp_path, monkeypatch):
    from mchjong_mortal_adapter import onnx_engine

    export = load_export_script()
    target = tmp_path / "model.onnx"
    target.write_bytes(b"existing model")
    staged_paths = []

    def save(_wrapper, _obs, destination, **kwargs):
        path = Path(destination)
        assert path != target and path.parent.parent == target.parent
        staged_paths.append(path)
        path.write_bytes(b"new model")

    torch = SimpleNamespace(onnx=SimpleNamespace(export=save), zeros=lambda *shape, dtype: np.zeros(shape, dtype=dtype), float32=np.float32,
                            inference_mode=nullcontext, from_numpy=lambda array: array)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(export, "_make_wrapper_module", lambda *args: object())
    perturbation = [0.2]

    class TestEngine:
        def __init__(self, path, **kwargs):
            assert path == staged_paths[-1] and path.read_bytes() == b"new model"

        def react_batch(self, obs, masks):
            q = np.where(masks, perturbation[0], -np.inf)
            return q.argmax(axis=1).tolist(), q.tolist(), masks, []

    monkeypatch.setattr(onnx_engine, "OnnxMortalEngine", TestEngine)
    kwargs = {"brain": lambda obs: obs, "dqn": lambda _, masks: SimpleNamespace(numpy=lambda: np.where(masks, 0, -np.inf)),
              "obs_channels": 780, "action_space": 44, "output_path": target, "version": 5}
    with pytest.raises(AssertionError, match="numerical parity failed"):
        export.export_mortal_v4_to_onnx(**kwargs)
    assert target.read_bytes() == b"existing model"
    assert list(tmp_path.iterdir()) == [target]
    perturbation[0] = 0.0
    assert export.export_mortal_v4_to_onnx(**kwargs) == 0.0
    assert target.read_bytes() == b"new model"
    assert list(tmp_path.iterdir()) == [target]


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
kind = "mortal-3p-onnx"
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
