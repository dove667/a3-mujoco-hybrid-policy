"""PPO updates from completed native rollouts of the public placement actor."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from placement_actor import ARCHITECTURE, ACTION_OFFSETS_M, FEATURES
from placement_chooser import PlacementChooser


def terminal_reward(episode):
    try:
        success = episode["success"]
        score = float(episode["score"])
        capacity = float(episode["max_score"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Malformed native terminal reward") from error
    if (type(success) is not bool or not math.isfinite(score + capacity)
            or capacity <= 0 or not 0 <= score <= capacity):
        raise ValueError("Malformed native terminal reward")
    return float(success) + .25 * score / capacity


def ppo_update(model, features, actions, old_logp, old_values, returns, *,
               epochs=4, batch_size=64, learning_rate=3e-4, seed=62850,
               optimizer_state=None):
    """Update only the residual actor; reject stale behavior and absent reward variation."""
    n = len(features)
    if (features.shape != (n, FEATURES) or n < 2
            or any(tensor.shape != (n,) for tensor in [actions, old_logp, old_values, returns])
            or actions.dtype != torch.long or actions.min() < 0
            or actions.max() >= len(ACTION_OFFSETS_M)
            or next(model.parameters()).device.type != "cpu"):
        raise ValueError("Invalid on-policy batch contract")
    if not all(torch.isfinite(tensor).all()
               for tensor in [features, old_logp, old_values, returns]):
        raise ValueError("Nonfinite on-policy batch")
    if returns.min() < 0 or returns.max() > 1.25:
        raise ValueError("Unexpected terminal reward scale")
    if float(returns.std(unbiased=False)) < 1e-8:
        raise ValueError("No reward variation; collect informative rollouts first")
    features, old_logp, old_values, returns = (
        tensor.detach() for tensor in [features, old_logp, old_values, returns])
    model.train()
    with torch.no_grad():
        behavior_logits, behavior_values = model(features)
        behavior_log_all = behavior_logits.log_softmax(-1)
        actual_logp = behavior_log_all.gather(1, actions[:, None]).squeeze(-1)
        if (not torch.allclose(actual_logp, old_logp, atol=1e-5, rtol=0)
                or not torch.allclose(behavior_values, old_values, atol=1e-5, rtol=0)):
            raise ValueError("Stored behavior probability/value differs from checkpoint")
        behavior_probability = behavior_log_all.exp()
    advantage = returns - old_values
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
    generator = torch.Generator().manual_seed(seed)
    prior_log = torch.full((len(ACTION_OFFSETS_M),), 1 / len(ACTION_OFFSETS_M)).log()
    history, stopped = [], False

    def behavior_kl():
        with torch.no_grad():
            current = model(features)[0].log_softmax(-1)
            return float((behavior_probability * (behavior_log_all - current)).sum(-1).mean())

    for epoch in range(epochs):
        for indices in torch.randperm(n, generator=generator).split(batch_size):
            logits, value = model(features[indices])
            log_all = logits.log_softmax(-1)
            logp = log_all.gather(1, actions[indices, None]).squeeze(-1)
            ratio = (logp - old_logp[indices]).exp()
            policy_loss = -torch.minimum(
                ratio * advantage[indices],
                ratio.clamp(.8, 1.2) * advantage[indices]).mean()
            value_loss = (value - returns[indices]).square().mean()
            probability = log_all.exp()
            entropy = -(probability * log_all).sum(-1).mean()
            prior_kl = (probability * (log_all - prior_log)).sum(-1).mean()
            loss = policy_loss + .5 * value_loss - .01 * entropy + .02 * prior_kl
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO loss")
            before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            previous_optimizer = copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            if behavior_kl() > .02:
                model.load_state_dict(before)
                optimizer.load_state_dict(previous_optimizer)
                stopped = True
                break
            history.append({"epoch": epoch + 1, "loss": float(loss.detach()),
                            "policy_loss": float(policy_loss.detach()),
                            "value_loss": float(value_loss.detach()),
                            "entropy": float(entropy.detach())})
        if stopped:
            break
    finite = all(torch.isfinite(parameter).all() for parameter in model.parameters())
    if not finite:
        raise ValueError("Nonfinite updated actor parameters")
    metrics = {"updates": len(history), "decisions": n, "exact_behavior_kl": behavior_kl(),
               "early_stopped_kl": stopped, "parameters_finite": finite,
               "mean_behavior_return": float(returns.mean()), "history": history}
    return metrics, optimizer.state_dict()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rollouts(folder, checkpoint):
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["status"] != "complete" or summary["received"] != summary["expected"]
            or any(row["status"] != "complete" for row in summary["results"])):
        raise ValueError("Require every planned native training episode to finish")
    for name in ["source-check-end.log", "model-check-end.log"]:
        path = folder / name
        if not path.is_file() or "FAILED" in path.read_text():
            raise ValueError("Training rollout source/model closure is unverified")
    configured = json.loads((folder / "configured-models.json").read_text())
    actors = [row for row in configured
              if row["configuration_key"] == "A3_PLACEMENT_RL_WEIGHTS"]
    if len(actors) != 1 or actors[0]["sha256"] != digest(checkpoint):
        raise ValueError("Training batch used another actor checkpoint")
    features, actions, logp, values, returns, audit = [], [], [], [], [], []
    for row in summary["results"]:
        directory = folder / row["id"]
        native = directory / "native-report.json"
        trace = directory / "policy-trace.json"
        report = json.loads(native.read_text())
        run = report["run"]
        if (run["policy"] != "placement_residual_policy:make_candidate"
                or run["workers"] != 1 or run["episodes"] != 1
                or run["protocol"] != "course-v1" or run["max_steps"] != 12000
                or run["git_commit"] != "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
                or run["protocol_sources_changed_during_run"]):
            raise ValueError("Training native protocol differs from the frozen large-task protocol")
        if len(report["episodes"]) != 1:
            raise ValueError("Training case contains more than one native episode")
        episode = report["episodes"][0]
        if episode["seed"] != row["seed"]:
            raise ValueError("Native training seed differs from declaration")
        reward = terminal_reward(episode)
        decisions = [event for event in json.loads(trace.read_text())
                     if event.get("event") == "placement_residual_decision"]
        if len({event["batch"] for event in decisions}) != len(decisions):
            raise ValueError("Placement decisions are not unique per batch")
        if any(event.get("selection_mode") != "stochastic_training" for event in decisions):
            raise ValueError("Evaluation/zero-control rollouts cannot be used as PPO exploration")
        for event in decisions:
            features.append(event["public_features"])
            actions.append(event["residual_action"])
            logp.append(event["log_probability"])
            values.append(event["value"])
            returns.append(reward)
        audit.append({"id": row["id"], "success": episode["success"],
                      "score": episode["score"], "max_score": episode["max_score"],
                      "terminal_reward": reward, "decisions": len(decisions),
                      "native_sha256": digest(native), "trace_sha256": digest(trace)})
    tensors = (torch.tensor(features, dtype=torch.float32),
               torch.tensor(actions, dtype=torch.long),
               torch.tensor(logp, dtype=torch.float32),
               torch.tensor(values, dtype=torch.float32),
               torch.tensor(returns, dtype=torch.float32))
    return tensors, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    if not output.is_relative_to(root / "experiments") or output.exists():
        parser.error("Require a fresh output directory inside server experiments")
    torch.set_num_threads(2)
    chooser = PlacementChooser(args.checkpoint)
    previous = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tensors, audit = load_rollouts(args.rollouts.resolve(), args.checkpoint)
    metrics, optimizer = ppo_update(
        chooser.model, *tensors, optimizer_state=previous.get("optimizer"))
    output.mkdir(parents=True)
    checkpoint = output / "actor.pt"
    torch.save({"architecture": ARCHITECTURE, "features": FEATURES,
                "offsets_m": list(ACTION_OFFSETS_M), "weights": chooser.model.state_dict(),
                "optimizer": optimizer, "algorithm": "PPO-native-terminal-reward-uniform-r1",
                "behavior_checkpoint_sha256": digest(args.checkpoint)}, checkpoint)
    report = {"status": "complete", "algorithm": "PPO",
              "reward": "native pass +0.25 placed fraction; offline reward only",
              "metrics": metrics, "behavior_episodes": audit,
              "behavior_native_passes": sum(row["success"] for row in audit),
              "behavior_native_cases": len(audit),
              "new_actor_native_performance": "Unmeasured; require fresh native evaluation",
              "actor_sha256": digest(checkpoint), "training_source_sha256": digest(Path(__file__))}
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"metrics", "behavior_episodes"}}))


if __name__ == "__main__":
    main()
