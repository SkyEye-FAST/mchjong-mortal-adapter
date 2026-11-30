"""Export Mortal v4 4p or Akagi 3p PyTorch checkpoints to ONNX and verify parity."""

import argparse
import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np


def _load_source_module(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"missing source module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_wrapper_module(brain: object, dqn: object):
    import torch

    class _MortalV4Export(torch.nn.Module):
        def __init__(self, b, d):
            super().__init__()
            self.brain = b
            self.dqn = d

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.dqn.net(self.brain(obs))

    return _MortalV4Export(brain, dqn).eval()


def export_mortal_v4_to_onnx(
    *,
    brain: object,
    dqn: object,
    obs_channels: int,
    action_space: int,
    output_path: Path,
    version: int = 4,
    opset_version: int = 17,
) -> float:
    import torch
    from mchjong_mortal_adapter.onnx_engine import OnnxMortalEngine

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _make_wrapper_module(brain, dqn)
    dummy_obs = torch.zeros(1, obs_channels, 34, dtype=torch.float32)

    export_kwargs: dict[str, object] = {
        "input_names": ["obs"],
        "output_names": ["va"],
        "dynamic_axes": {"obs": {0: "batch"}, "va": {0: "batch"}},
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        torch.onnx.export(wrapper, dummy_obs, str(output_path), **export_kwargs)

    rng = np.random.default_rng(2026)
    test_obs = rng.standard_normal((3, obs_channels, 34), dtype=np.float32)
    test_masks = rng.random((3, action_space)) > 0.4
    test_masks[:, -1] = True

    with torch.inference_mode():
        phi = brain(torch.from_numpy(test_obs))
        torch_q = dqn(phi, torch.from_numpy(test_masks)).numpy()
    torch_actions = torch_q.argmax(axis=-1).tolist()

    onnx_engine = OnnxMortalEngine(
        output_path,
        action_space=action_space,
        obs_channels=obs_channels,
        name="parity-check",
        version=version,
    )
    onnx_actions, onnx_q_list, _, _ = onnx_engine.react_batch(
        [row for row in test_obs],
        [row for row in test_masks],
    )
    onnx_q = np.asarray(onnx_q_list, dtype=np.float32)
    finite_mask = np.isfinite(torch_q)
    assert np.array_equal(finite_mask, np.isfinite(onnx_q)), "masked -inf positions diverged"
    max_diff = float(np.max(np.abs(torch_q[finite_mask] - onnx_q[finite_mask])))
    if max_diff >= 1e-4:
        raise AssertionError(f"ONNX numerical parity failed: max_abs_diff={max_diff}")
    if onnx_actions != torch_actions:
        raise AssertionError(f"ONNX argmax mismatch: {onnx_actions} != {torch_actions}")
    return max_diff


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, choices=[3, 4], required=True)
    parser.add_argument("--version", type=int, choices=[4, 5], default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Path to mortal.pth (defaults to <sanma-runtime>/mortal.pth for 3p v4)")
    parser.add_argument("--mortal-checkout", type=Path, help="Official Mortal or mortal-sanma checkout")
    parser.add_argument("--libriichi-path", type=Path, help="Directory containing compiled libriichi extension")
    parser.add_argument("--libriichi-4p-path", type=Path, help="Alias for --libriichi-path (4p)")
    parser.add_argument("--module-name", default="libriichi", help="Python module name of the compiled extension")
    parser.add_argument("--sanma-runtime", type=Path, help="Extracted Akagi release3p directory (3p v4)")
    return parser.parse_args(argv)


def main() -> None:
    import torch

    args = parse_args()
    libriichi_dir = args.libriichi_path or args.libriichi_4p_path
    if args.players == 4:
        if args.version != 4:
            raise SystemExit("--players 4 only supports --version 4")
        if not (args.mortal_checkout and args.model and libriichi_dir):
            raise SystemExit("--players 4 requires --mortal-checkout, --model, and --libriichi-path")
        lib_path = libriichi_dir.resolve(strict=True)
        sys.path.insert(0, str(lib_path))
        model_mod = _load_source_module("_export_mortal4_model", args.mortal_checkout.resolve(strict=True) / "mortal" / "model.py")
        model_path = args.model.resolve(strict=True)
        obs_channels, action_space = 1012, 46
    elif args.version == 5:
        if not (args.mortal_checkout and args.model and libriichi_dir):
            raise SystemExit("--players 3 --version 5 requires --mortal-checkout, --model, and --libriichi-path")
        lib_path = libriichi_dir.resolve(strict=True)
        sys.path.insert(0, str(lib_path))
        if args.module_name != "libriichi":
            import importlib
            sys.modules["libriichi"] = importlib.import_module(args.module_name)
        model_mod = _load_source_module("_export_sanma5_model", args.mortal_checkout.resolve(strict=True) / "mortal" / "model.py")
        model_path = args.model.resolve(strict=True)
        obs_channels, action_space = 780, 44
    else:
        if not args.sanma_runtime:
            raise SystemExit("--players 3 --version 4 requires --sanma-runtime")
        runtime = args.sanma_runtime.resolve(strict=True)
        sys.path.insert(0, str(runtime))
        model_mod = _load_source_module("_export_akagi3_model", runtime / "model.py")
        model_path = (args.model or runtime / "mortal.pth").resolve(strict=True)
        obs_channels, action_space = 775, 44

    state = torch.load(model_path, weights_only=True, map_location="cpu")
    version = state["config"]["control"]["version"]
    if version != args.version:
        raise ValueError(f"Expected Mortal version {args.version} checkpoint, got {version}")
    brain = model_mod.Brain(version=version, **state["config"]["resnet"]).eval()
    dqn = model_mod.DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])

    max_diff = export_mortal_v4_to_onnx(
        brain=brain,
        dqn=dqn,
        obs_channels=obs_channels,
        action_space=action_space,
        output_path=args.output.resolve(),
        version=version,
    )
    print(f"Exported {args.players}p v{version} ONNX to {args.output.resolve()} (max_abs_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
