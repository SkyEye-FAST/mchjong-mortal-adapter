"""ONNX Runtime inference engine matching Mortal v4 Dueling DQN semantics."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def dueling_q_values(
    raw: np.ndarray,
    masks: Sequence[np.ndarray],
) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
    raw_arr = np.asarray(raw, dtype=np.float32)
    mask_arr = np.stack(masks, axis=0).astype(bool)
    v = raw_arr[:, :1]
    a = raw_arr[:, 1:]
    a_sum = np.where(mask_arr, a, 0.0).sum(axis=-1, keepdims=True)
    mask_sum = np.maximum(mask_arr.sum(axis=-1, keepdims=True), 1)
    q_out = np.where(mask_arr, v + a - (a_sum / mask_sum), -np.inf).astype(np.float32)
    actions = q_out.argmax(axis=-1)
    return (
        actions.tolist(),
        q_out.tolist(),
        mask_arr.tolist(),
        [True] * len(actions),
    )


class OnnxMortalEngine:
    """Drop-in CPU inference engine for libriichi / libriichi3p MortalBatchAgent."""

    engine_type = "mortal"
    is_oracle = False
    enable_quick_eval = True
    enable_rule_based_agari_guard = True

    def __init__(
        self,
        model_path: Path,
        *,
        action_space: int,
        obs_channels: int,
        name: str,
        version: int = 4,
        intra_op_threads: int = 1,
    ):
        import onnxruntime as ort

        resolved = model_path.resolve(strict=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        in_shape = input_meta.shape
        out_shape = output_meta.shape
        if len(in_shape) >= 3:
            if isinstance(in_shape[1], int) and in_shape[1] != obs_channels:
                raise ValueError(f"ONNX model {resolved} expects {in_shape[1]} channels, expected {obs_channels}")
            if isinstance(in_shape[2], int) and in_shape[2] != 34:
                raise ValueError(f"ONNX model {resolved} expects width {in_shape[2]}, expected 34")
        if len(out_shape) >= 2 and isinstance(out_shape[1], int) and out_shape[1] != 1 + action_space:
            raise ValueError(
                f"ONNX model {resolved} outputs {out_shape[1]} values, expected {1 + action_space}"
            )
        self.input_name = input_meta.name
        self.output_name = output_meta.name
        self.name = name
        self.version = version

    def react_batch(
        self,
        obs: Sequence[np.ndarray],
        masks: Sequence[np.ndarray],
        invisible_obs: Sequence[np.ndarray] | None = None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        obs_arr = np.stack(obs, axis=0).astype(np.float32, copy=False)
        raw = np.asarray(self.session.run([self.output_name], {self.input_name: obs_arr})[0], dtype=np.float32)
        return dueling_q_values(raw, masks)
