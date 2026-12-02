"""Use public grip consistency to bound small contradictory visual pose updates."""

from collections import deque
import numpy as np

CARRY_STAGES = {"TRIAL_LIFT", "LIFT", "TRANSPORT", "PLACE", "INNER_TARGET_VIEW"}


def stable_pads(pads, minimum=1.):
    pads=np.asarray(pads,dtype=float)
    return (pads.shape==(2,) and np.isfinite(pads).all() and min(pads)>=minimum
            and max(pads)<=2.2 and abs(pads[0]-pads[1])<=.25)


class CarryPoseGate:
    def __init__(self, emit):
        self.emit=emit
        self.key=None
        self.history=deque(maxlen=8)
        self.last_rejected=False
        self.rejected=0

    def filter(self, scene, *, stage, key, pads, opening, expected_count, verified, minimum_force=1.):
        self.last_rejected=False
        if key!=self.key or stage not in CARRY_STAGES:
            self.key=key
            self.history.clear()
        if stage not in CARRY_STAGES:
            return scene
        self.history.append((float(opening),np.asarray(pads,dtype=float).copy()))
        held=dict(scene.get("held") or {})
        if "pose_confidence_before_tactile_gate" in held:
            held["pose_confidence"]=held.pop("pose_confidence_before_tactile_gate")
            held.pop("pose_rejection_reason",None)
        count=held.get("count",scene.get("held_count"))
        count_conf=float(held.get("count_confidence",scene.get("held_count_confidence",0)) or 0)
        slip=float(held.get("slip_m",scene.get("slip_m",0)) or 0)
        pose_conf=float(held.get("pose_confidence",0) or 0)
        stable=(len(self.history)==8
                and all(stable_pads(force,minimum_force) for _,force in self.history)
                and (max(x[0] for x in self.history)-min(x[0] for x in self.history))*.085<=.0008)
        reject=(verified and stable and count==expected_count and count_conf>=.6
                and pose_conf>=.6 and .004<slip<=.008)
        if reject:
            held["pose_confidence_before_tactile_gate"]=pose_conf
            held["pose_confidence"]=0.
            held["pose_rejection_reason"]="bounded visual displacement conflicts with stable bilateral grip and held count"
            self.last_rejected=True
            self.rejected+=1
            if self.rejected<=6:
                self.emit({"event":"tactile_consistency_pose_rejection","key":str(key),
                           "raw_slip_m":slip,"raw_pose_confidence":pose_conf,"count":count,
                           "count_confidence":count_conf,"pads_n":np.asarray(pads).tolist(),
                           "opening":float(opening),"maximum_rejected_slip_m":.008})
        return {**scene,"held":held}


class CarryControlHooks:
    def __init__(self, control, emit, *, retain_opening, filter_pose):
        self.control=control
        self.emit=emit
        self.retain_opening=retain_opening
        self.filter_pose=filter_pose
        self.gate=CarryPoseGate(emit)
        self.original_recovery=control._start_source_recovery
        self.original_update=control._held_update
        self.original_servo=control._servo
        control._start_source_recovery=self.recover
        control._held_update=self.update
        control._servo=self.servo

    def restore(self):
        self.control._start_source_recovery=self.original_recovery
        self.control._held_update=self.original_update
        self.control._servo=self.original_servo

    def recover(self, reason, carrying=False):
        control=self.control
        commanded=float(control.opening)
        pads=np.asarray(control._obs["observation.force"])[12:14]
        qualified=self.retain_opening and carrying and stable_pads(pads,control._stable_force)
        held=dict((control._scene or {}).get("held") or {})
        self.original_recovery(reason,carrying=carrying)
        if qualified and control.stage in {"RECOVER_PATH","RECOVER_LOWER"}:
            measured_command=float(control.opening)
            control.opening=min(measured_command,commanded)
            self.emit({"event":"retain_carrying_recovery_command","controller_step":control.total_steps,
                       "reason":reason,"previous_command":commanded,"recovery_measured_command":measured_command,
                       "retained_command":control.opening,"pads_n":pads.tolist(),"held_scene":held})

    def update(self, scene):
        control=self.control
        if self.filter_pose:
            observation=control._obs
            report=control.current_report or {}
            revised=self.gate.filter(
                scene,stage=control.stage,key=control.batch_index,
                pads=observation["observation.force"][12:14],opening=control.actual_opening,
                expected_count=control.count,verified=report.get("grasp_verified") is True,
                minimum_force=control._stable_force,
            )
            if "held" in revised:
                scene["held"]=revised["held"]
        return self.original_update(scene)

    def servo(self, observation, target, rotation, speed=.004, tolerance=.0025):
        if self.filter_pose and self.gate.last_rejected and self.control.stage in CARRY_STAGES:
            speed=min(speed,.003)
        return self.original_servo(observation,target,rotation,speed,tolerance)

    def after_action(self):
        if self.filter_pose and self.gate.last_rejected and self.control.stage in CARRY_STAGES:
            self.control._request_held_refresh=True
