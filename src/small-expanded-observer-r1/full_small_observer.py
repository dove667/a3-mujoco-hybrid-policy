"""Record public-derived source and held-pose evidence for full native episodes."""

import json
import os
from pathlib import Path
from public_controller_readout import plain_value,policy_controller
from source_scene_probe import GROUP_FIELDS,LOCAL_FIELDS,selected
from upright_grid_policy import make_candidate


class FullSceneObserver:
    def __init__(self,wrapped,output):
        self.wrapped=wrapped
        self.output=Path(output)
        self.steps=0
        self.closed=False
        if self.output.exists():
            raise FileExistsError("Preserve the existing episode evidence")

    def __getattr__(self,name):
        return getattr(self.wrapped,name)

    def reset(self,context):
        if self.steps:
            raise ValueError("Use a separate process/artifact directory for each episode")
        self.wrapped.reset(context)

    @property
    def finished(self):
        return self.wrapped.finished

    def act(self,observation,task=""):
        before=policy_controller(self.wrapped) if self.wrapped.started else None
        previous=None if before is None else before.stage
        action=self.wrapped.act(observation,task)
        control=policy_controller(self.wrapped)
        row={"step":self.steps,"previous_stage":previous,"scope":"public-derived policy diagnostics"}
        if control is not None:
            scene=control._scene or {}
            actor=getattr(self.wrapped.inner,"policy",None) or getattr(self.wrapped.inner,"active",None)
            actor=getattr(actor,"transfer",actor)
            vision=getattr(actor,"vision",None)
            batch=control.batch_index
            ledger=control.batch_ledger
            row.update(
                returned_stage=control.stage,controller_step=control.total_steps,
                group=selected(scene.get("group") or {},GROUP_FIELDS),
                local_align=selected(scene.get("local_align") or {},LOCAL_FIELDS),
                held=scene.get("held") or {},
                visual_held_reference=getattr(vision,"v6_held_reference",None),
                visual_held_method=getattr(vision,"v6_held_method",None),
                wrist_calibration=scene.get("wrist_calibration"),
                grasp_reference_eef=getattr(self.wrapped.reference,"eef",None),
                actual_opening=control.actual_opening,commanded_opening=control.opening,
                report=control.current_report,
                ledger=None if batch>=len(ledger) else ledger[batch],
            )
        self.output.parent.mkdir(parents=True,exist_ok=True)
        with self.output.open("a") as stream:
            stream.write(json.dumps(plain_value(row))+"\n")
        self.steps+=1
        return action

    def close(self):
        if not self.closed:
            self.wrapped.events.append({"event":"full_public_scene_observation",
                "steps":self.steps,"scope":"Full native episode, unchanged action and completion behavior"})
            self.closed=True
        self.wrapped.close()


def make_policy():
    output=Path(os.environ["A3_PUBLIC_FRAME_DIR"]).parent/"control-scenes.jsonl"
    return FullSceneObserver(make_candidate(),output)
