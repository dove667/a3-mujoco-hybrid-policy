"""Collect one bounded placement learning trial with offline-only identity rewards."""

import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.diagnostics import json_value
from public_controller_readout import policy_controller

from forced_late_policy import make_forced
from native_case_closure import digest
from replay_sealed_packet_motion import packet_windows
from replay_small_return_physics import matrix
from short_placement_trial import ShortPlacementTrial
from stable_packet_return import stable_packet_return


def valid_target_ids(env):
    """Read offline label identities, never passed to the public policy."""
    if getattr(env, "_spare_body", None) is not None:
        raise ValueError(
            "This learning collector currently requires one physical target"
        )
    return [
        [
            i
            for i in range(len(env._cookie_bodies))
            if env.privileged_cookie_in_target(i)
        ]
    ]


class OfflineTrialObserver:
    def __init__(self, env, trial, output):
        self.env, self.trial = env, trial
        self.resources = ExitStack()
        self.stream = self.resources.enter_context(
            gzip.open(output / "commands-and-labels.jsonl.gz", "xt", compresslevel=3)  # noqa: SIM115 - owned by ExitStack
        )
        self.positions, self.wrists, self.rotations = [], [], []
        self.commands, self.valid_after = [], []
        self.decision_step = None
        self.prior_ids = None
        self.requested_count = None
        original_reset, original_step = env.reset, env.step

        def reset(*args, **kwargs):
            result = original_reset(*args, **kwargs)
            self.observation = result[0]
            return result

        def step(command):
            # Commands have already been selected from public observations here.
            eef = np.asarray(self.observation["observation.eef_pose"][:7])
            self.positions.append(env.data.xpos[list(env._cookie_bodies)].copy())
            self.wrists.append(eef[:3].copy())
            self.rotations.append(matrix(eef[3:]))
            control = policy_controller(trial.inner)
            if trial.decision is not None and self.decision_step is None:
                self.decision_step = len(self.commands)
                self.prior_ids = valid_target_ids(env)
                self.requested_count = int(control.count)
            row = {
                "step": len(self.commands),
                "action": np.asarray(command).tolist(),
                "action_source": "short_trial_final_return",
                "executed_phase": (
                    "TRAINING_WITHDRAWAL"
                    if trial.public_height_goal is not None
                    else getattr(control, "stage", None)
                ),
                "batch": getattr(control, "batch_index", None),
                "eef_pose_public": eef.tolist(),
                "force_public": np.asarray(
                    self.observation["observation.force"]
                ).tolist(),
            }
            result = original_step(command)
            ids = valid_target_ids(env)
            self.valid_after.append({"valid_ids_by_target": ids})
            self.commands.append(row)
            self.stream.write(
                json.dumps(
                    {
                        **row,
                        "offline_valid_ids_after": ids,
                        "offline_native_success": bool(result[4].get("success", False)),
                    }
                )
                + "\n"
            )
            self.observation = result[0]
            return result

        env.reset, env.step = reset, step

    def close(self, output):
        self.resources.close()
        np.savez_compressed(
            output / "offline-payload-motion.npz",
            positions=np.asarray(self.positions),
            wrists=np.asarray(self.wrists),
            rotations=np.asarray(self.rotations),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    if (
        case["task"]
        not in {
            "2x10",
            "2x10-partial-gaps",
            "2x10-tilted",
            "2x10-cross-column",
            "2x10-missing-columns",
            "2x10-whole-row-lean",
        }
        or case["profile"] != "basic"
        or case["action"] not in range(5)
        or case["selected_batch"] not in range(3)
    ):
        raise ValueError("Invalid registered short-trial contract")
    args.output.mkdir(exist_ok=False)
    (args.output / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    os.environ["A3_STABLE_PLACEMENT_ACTION"] = str(case["action"])
    os.environ["A3_STABLE_PLACEMENT_BATCH"] = str(case["selected_batch"])
    os.environ["A3_PUBLIC_FRAME_DIR"] = str(args.output / "policy-prefix-frames")
    inner = make_forced()
    trial = ShortPlacementTrial(
        inner,
        selected_batch=case["selected_batch"],
        policy_limit=case["policy_limit"],
        settle_steps=240,
    )
    benchmark = make_cookie_benchmark(
        case["task"],
        profile="basic",
        protocol="course-v1",
        max_steps=case["policy_limit"] + 240,
    )
    env = benchmark.create_env(render_cameras=True)
    observer = OfflineTrialObserver(env, trial, args.output)
    proof = {
        "status": "running",
        "scope": "Short placement learning trial, not a full native benchmark episode",
        "case": case,
        "learning_updates": 0,
        "actor_inputs": "Public RGB/state/contact and own operation progress; private labels remain in external observer",
        "native_samples_added_to_benchmark": 0,
    }
    try:
        result = benchmark.run_episode(trial, case["seed"], env=env)
        if trial.decision is not None and trial.decision["action"] != case["action"]:
            raise ValueError("Executed residual differs from registered action")
        packets = packet_windows(
            observer.commands, observer.positions, observer.wrists, observer.rotations
        )
        eligible = [
            p
            for p in packets
            if observer.decision_step is not None
            and p["lift_end_motor"] <= observer.decision_step
            and observer.commands[p["lift_end_motor"]]["batch"]
            == case["selected_batch"]
        ]
        packet = eligible[-1] if eligible else None
        reward = None
        if observer.decision_step is None:
            reason = "no_placement_decision"
        elif trial.tail_steps != 240:
            reason = "incomplete_fixed_settling_tail"
        elif packet is None or packet["status"] != "measured":
            reason = "actual_payload_identity_unresolved"
        else:
            reward = stable_packet_return(
                observer.valid_after,
                packet_ids=packet["identity"]["indices"],
                prior_ids_by_target=observer.prior_ids,
                intended_target=0,
                requested_count=observer.requested_count,
                tail_steps=60,
            )
            reason = "scored"
        proof.update(
            status="complete",
            reward_status=reason,
            reward=reward,
            decision=trial.decision,
            decision_step=observer.decision_step,
            actual_packet=packet,
            measured_packets=packets,
            prior_ids_by_target=observer.prior_ids,
            policy_steps=trial.policy_steps,
            tail_steps=trial.tail_steps,
            stop_reason=trial.stop_reason,
            final_public_height_goal=trial.public_height_goal,
            final_valid_ids_by_target=observer.valid_after[-1]["valid_ids_by_target"],
            total_commands=len(observer.commands),
            native_prefix_outcome={
                "score": result.score,
                "success": result.success,
                "note": "Partial learning horizon; excluded from benchmark denominators",
            },
        )
        (args.output / "policy-prefix-trace.json").write_text(
            json.dumps(inner.trace, default=json_value) + "\n"
        )
    except BaseException as error:
        proof.update(status="failed", error=repr(error))
        raise
    finally:
        try:
            observer.close(args.output)
        finally:
            try:
                env.close()
            finally:
                try:
                    inner.close()
                finally:
                    proof["collector_sha256"] = digest(Path(__file__))
                    proof["commands_sha256"] = digest(
                        args.output / "commands-and-labels.jsonl.gz"
                    )
                    (args.output / "result.json").write_text(
                        json.dumps(proof, indent=2, default=json_value) + "\n"
                    )
    print(
        json.dumps(
            {
                k: proof[k]
                for k in (
                    "status",
                    "reward_status",
                    "reward",
                    "policy_steps",
                    "tail_steps",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
