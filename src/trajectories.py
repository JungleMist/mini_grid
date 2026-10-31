"""State-based episode diagnostics, deliberately separate from policy inputs."""


def transition_events(before, after, reached_goal=False):
    events = []
    if (before["carrying"] is None or before["carrying"]["type"] != "key") and (
            after["carrying"] is not None and after["carrying"]["type"] == "key"):
        events.append("picked_key")
    old_doors = {tuple(door["position"]): door for door in before["doors"]}
    for door in after["doors"]:
        old = old_doors[tuple(door["position"])]
        if old["is_locked"] and not door["is_locked"]:
            events.append("unlocked_door")
        if not old["is_open"] and door["is_open"]:
            events.append("opened_door")
    if reached_goal:
        events.append("reached_goal")
    return events


def describe_trajectory(trajectory):
    stages = ("none", "picked_key", "unlocked_door", "opened_door", "reached_goal")
    completed = {event for step in trajectory for event in step["events"]}
    states = [(tuple(step["position"]), step["direction"]) for step in trajectory]
    if trajectory:
        final = trajectory[-1]["state_after"]
        states.append((tuple(final["position"]), final["direction"]))
    return {"last_completed_stage": max(stages, key=lambda s: stages.index(s) if s in completed else 0),
            "repeated_state_visits": len(states) - len(set(states))}
