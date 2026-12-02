"""Fine-tune the small three- and four-player policies on simulated hands."""

import argparse
import copy
import json
import math
import runpy
import struct
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file


GEOMETRY = {3: (37, 27, 60), 4: (39, 34, 82)}
TEMPERATURE = 3.0
MODIFICATION = "Converted to ONNX and fine-tuned on simulated hands."


class Policy(torch.nn.Module):
    """Keep the pretrained feature extractor frozen and train only the head."""

    def __init__(self, weights, forward):
        super().__init__()
        self.folded_forward = forward
        self.weight_names = {key: key.replace(".", "_") for key in weights}
        for key, tensor in weights.items():
            if key.startswith("head."):
                self.register_parameter(self.weight_names[key], torch.nn.Parameter(tensor))
            else:
                self.register_buffer(self.weight_names[key], tensor)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        weights = {key: getattr(self, name) for key, name in self.weight_names.items()}
        return self.folded_forward(weights, obs)


@torch.no_grad()
def play(simulator, players, first_seed, deals, baseline, policy, explore=False):
    """Play every deal once from each seat, with the baseline in other seats."""
    channels, tiles, actions = GEOMETRY[players]
    row_format = np.dtype([
        ("game", "<u4"),
        ("seat", "u1"),
        ("mask", "u1", actions),
        ("obs", "<f4", (channels, tiles)),
    ])
    outcomes = []
    trajectory = []
    for offset in range(0, deals, 48):
        block = min(48, deals - offset)
        command = [str(simulator), str(players), str(first_seed + offset), str(block)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sim:
            while header := sim.stdout.read(4):
                (count,) = struct.unpack("<I", header)
                if count == 0xFFFFFFFF:
                    scores = sim.stdout.read(block * players * 4)
                    outcomes.append(np.frombuffer(scores, dtype="<i4").reshape(block, players))
                    break
                if not count:
                    continue
                data = np.frombuffer(sim.stdout.read(count * row_format.itemsize), dtype=row_format, count=count)
                obs = torch.from_numpy(data["obs"].copy())
                mask = torch.from_numpy(data["mask"].astype(bool))
                own = data["game"] % players == data["seat"]
                logits = baseline(obs)
                if own.any() and (explore or policy is not baseline):
                    logits[own] = policy(obs[own])
                logits.masked_fill_(~mask, -1e9)
                selected = logits.argmax(dim=1)
                if explore and own.any():
                    log_probs = (logits[own] / TEMPERATURE).log_softmax(dim=1)
                    chosen = torch.multinomial(log_probs.exp(), 1)
                    selected[own] = chosen.squeeze(1)
                    game_ids = data["game"][own].astype(np.int64) + offset * players
                    trajectory.append((obs[own], mask[own], chosen, log_probs.gather(1, chosen), game_ids))
                sim.stdin.write(selected.numpy().astype(np.uint8).tobytes())
                sim.stdin.flush()
            if sim.wait() != 0 or len(outcomes) != offset // 48 + 1:
                raise RuntimeError(f"Simulation failed at seed {first_seed + offset}")
    return np.concatenate(outcomes), trajectory


def update(policy, baseline, optimizer, trajectory, score_delta) -> float:
    """Do a short clipped policy update with a KL penalty to the seed model."""
    observations, masks, choices, prior_log_probs, ids = zip(*trajectory)
    obs = torch.cat(observations)
    mask = torch.cat(masks)
    chosen = torch.cat(choices)
    prior_logp = torch.cat(prior_log_probs)
    game_ids = np.concatenate(ids)
    advantage = torch.from_numpy(np.tanh(score_delta.reshape(-1)[game_ids] / 8000).astype(np.float32))
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(0.01)

    with torch.no_grad():
        reference = torch.cat([
            (baseline(x).masked_fill(~m, -1e9) / TEMPERATURE).log_softmax(dim=1)
            for x, m in zip(obs.split(1024), mask.split(1024))
        ])

    for _ in range(2):
        for batch in torch.randperm(len(obs)).split(512):
            logp = (policy(obs[batch]).masked_fill(~mask[batch], -1e9) / TEMPERATURE).log_softmax(dim=1)
            ratio = (logp.gather(1, chosen[batch]) - prior_logp[batch]).exp().squeeze(1)
            reward = advantage[batch]
            objective = torch.minimum(ratio * reward, ratio.clamp(0.85, 1.15) * reward).mean()
            original = reference[batch]
            kl = (original.exp() * (original - logp)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            (-objective + 0.3 * kl).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
    return float(kl.detach())


def evaluate(base_scores, candidate_scores) -> dict[str, float | int | list[float]]:
    """Use the deal, rather than the seat, as the independent sampling unit."""
    delta = (candidate_scores - base_scores).mean(axis=1)
    mean_delta = float(delta.mean())
    radius = 1.96 * float(delta.std(ddof=1)) / math.sqrt(len(delta))
    return {
        "deals": len(delta),
        "seat_hands": int(candidate_scores.size),
        "points_per_hand": mean_delta,
        "confidence_interval_95": [mean_delta - radius, mean_delta + radius],
    }


def export(policy, players, output, verification_obs) -> None:
    """Export and verify dynamic-batch CPU inference against the trained policy."""
    with torch.no_grad():
        torch.onnx.export(
            policy,
            (verification_obs[:1],),
            output,
            input_names=["obs"],
            output_names=["logits"],
            dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        expected = policy(verification_obs).numpy()
    graph = onnx.load(output)
    graph.graph.name = f"riichi_{players}p"
    onnx.helper.set_model_props(graph, {
        "license": "Apache-2.0",
        "players": str(players),
        "modification": MODIFICATION,
    })
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    (actual,) = session.run(["logits"], {"obs": verification_obs.numpy()})
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3, equal_nan=False)


def main() -> None:
    """Train, select on validation deals and report a separate holdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-bot", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Folded baseline safetensors checkpoint")
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--players", type=int, choices=[3, 4], required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--train-deals", type=int, default=480)
    parser.add_argument("--validation-deals", type=int, default=288)
    parser.add_argument("--holdout-deals", type=int, default=960)
    args = parser.parse_args()
    players = args.players
    if args.iterations < 1 or min(args.train_deals, args.validation_deals, args.holdout_deals) < 2:
        parser.error("use at least one iteration and at least two deals in each split")
    torch.set_num_threads(2)
    torch.manual_seed(20261202 + players)
    forward = runpy.run_path(str(args.native_bot / "train/parity_check.py"))["folded_forward"]
    weights = load_file(args.weights)
    baseline = Policy(weights, forward).eval().requires_grad_(False)
    policy = copy.deepcopy(baseline)
    policy.head_weight.requires_grad_(True)
    policy.head_bias.requires_grad_(True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-4, weight_decay=0)

    validation_seed = 10_000_000
    holdout_seed = 20_000_000
    sim = args.simulator
    base_validation, _ = play(sim, players, validation_seed, args.validation_deals, baseline, baseline)
    print(f"{players}p baseline validation completed", flush=True)
    selection = []
    best = None
    for iteration in range(args.iterations):
        train_seed = 100_000 + iteration * args.train_deals
        reference, _ = play(sim, players, train_seed, args.train_deals, baseline, baseline)
        exploratory, trajectory = play(sim, players, train_seed, args.train_deals, baseline, policy, explore=True)
        kl = update(policy, baseline, optimizer, trajectory, exploratory - reference)
        current, _ = play(sim, players, validation_seed, args.validation_deals, baseline, policy)
        metrics = evaluate(base_validation, current)
        selection.append(metrics)
        print(f"{players}p iteration {iteration + 1}: {metrics}, KL={kl:.4f}", flush=True)
        if best is None or metrics["points_per_hand"] > best[0]:
            best = (metrics["points_per_hand"], iteration + 1, copy.deepcopy(policy))

    _, selected_iteration, candidate = best
    base_holdout, _ = play(sim, players, holdout_seed, args.holdout_deals, baseline, baseline)
    candidate_holdout, _ = play(sim, players, holdout_seed, args.holdout_deals, baseline, candidate)
    holdout = evaluate(base_holdout, candidate_holdout)
    print(f"{players}p holdout: {holdout}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    export(candidate, players, args.output / f"riichi-{players}p.onnx", trajectory[0][0][:8])
    report = {"players": players, "selected_iteration": selected_iteration, "validation": selection, "holdout": holdout}
    (args.output / f"riichi-{players}p.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
