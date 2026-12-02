"""Compute reward-to-go offline, retaining losses and bounding secondary objectives."""
import math

PLACEMENT_PHASES = frozenset({"PLACE", "OPEN", "RETRACT"})
TILT_THRESHOLD_DEG = 20.0
BAD_CONTACT_HOLD_STEPS = 5
BAD_CONTACT_COST_PER_COOKIE = .01
MAX_BAD_CONTACT_COST = .05
MAX_TIME_COST = .025


def step_rewards(records, phases, *, capacity, budget, native_success):
    """Native pass plus signed count potential, bounded time and persistent tilt costs."""
    if (len(records) != len(phases) or not records or capacity <= 0
            or budget <= 0 or len(records) > budget or type(native_success) is not bool):
        raise ValueError("Invalid process reward contract")
    rewards, audit = [], []
    streak, charged = {}, set()
    paid = 0.
    previous_count = records[0]["target_count"] - records[0]["target_count_delta"]
    for step, (row, phase) in enumerate(zip(records, phases, strict=True)):
        count = row["target_count"]
        delta = row["target_count_delta"]
        if (row["native_step"] != step or not 0 <= count <= capacity
                or count - previous_count != delta):
            raise ValueError("Missing steps or inconsistent signed count increments")
        quality = row["quality_offline_after_step"]
        tilt = quality["cookie_tilt_deg"]
        if not all(math.isfinite(x) and 0 <= x <= 90 for x in tilt):
            raise ValueError("Invalid offline tilt label")
        bad = set()
        for cookie in quality["target_wall_contact_cookie_ids"]:
            if not 0 <= cookie < len(tilt):
                raise ValueError("Contact cookie index outside geometry labels")
            if phase in PLACEMENT_PHASES and tilt[cookie] >= TILT_THRESHOLD_DEG:
                bad.add(cookie)
        for cookie in set(streak) | bad:
            streak[cookie] = streak.get(cookie, 0) + 1 if cookie in bad else 0
        newly_charged = {cookie for cookie in bad
                         if streak[cookie] >= BAD_CONTACT_HOLD_STEPS and cookie not in charged}
        penalty = min(MAX_BAD_CONTACT_COST - paid,
                      BAD_CONTACT_COST_PER_COOKIE * len(newly_charged))
        paid += penalty
        charged.update(newly_charged)
        reward = .25 * delta / capacity - MAX_TIME_COST / budget - penalty
        if step == len(records) - 1:
            reward += float(native_success)
        rewards.append(reward)
        if delta or newly_charged:
            audit.append({"native_step": step, "signed_count_delta": delta,
                          "new_bad_contact_cookie_ids": sorted(newly_charged),
                          "bad_contact_cost": penalty})
        previous_count = count
    return rewards, {"bad_contact_cost": paid, "time_cost": MAX_TIME_COST * len(records) / budget,
                     "events": audit, "native_success_reward": float(native_success)}


def decision_returns(rewards, decision_steps):
    """Use undiscounted future rewards for the action chosen before native step t."""
    if (any(type(step) is not int or not 0 <= step < len(rewards) for step in decision_steps)
            or len(set(decision_steps)) != len(decision_steps)
            or decision_steps != sorted(decision_steps)):
        raise ValueError("Decision steps must be ordered, unique and in range")
    suffix = [0.] * (len(rewards) + 1)
    for step in range(len(rewards) - 1, -1, -1):
        suffix[step] = rewards[step] + suffix[step + 1]
    return [suffix[step] for step in decision_steps]


def leave_one_out_baselines(episode_returns, groups):
    """Each episode uses other complete episodes in the same initial context."""
    if len(episode_returns) != len(groups) or not all(math.isfinite(x) for x in episode_returns):
        raise ValueError("Invalid grouped returns")
    result = []
    for index, group in enumerate(groups):
        others = [reward for j, reward in enumerate(episode_returns)
                  if j != index and groups[j] == group]
        if not others:
            raise ValueError("A group needs at least two complete trajectories")
        result.append(sum(others) / len(others))
    return result
