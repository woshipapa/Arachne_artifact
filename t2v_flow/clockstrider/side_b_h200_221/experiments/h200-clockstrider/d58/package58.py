"""Path constant imported by the offline auditors. Deployment is excluded."""

EXP = "experiments/h200-clockstrider/"


def replacement(plan):
    """Only paired unified runs carry the new enrollment."""
    return plan.get("world") == 16 and "unified" in plan
