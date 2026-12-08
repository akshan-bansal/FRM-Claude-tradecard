"""Zone rules for the Security Monitor: intrusion and loitering."""
from __future__ import annotations

from genmachine import budgets


def _inside(x: float, y: float, poly: list[list[float]]) -> bool:
    """Ray casting point-in-polygon test."""
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < xi + (y - yi) * (xj - xi) / (yj - yi):
            inside = not inside
        j = i
    return inside


def evaluate_zone(zone: dict, track: list[list[float]], authorized: bool) -> dict:
    """track: [[t_seconds, x, y], ...] foot points of one tracked person, in time order."""
    entered, longest, run_start = False, 0.0, None
    for t, x, y in track:
        if _inside(x, y, zone["polygon"]):
            entered = True
            run_start = t if run_start is None else run_start
            longest = max(longest, t - run_start)
        else:
            run_start = None
    if authorized:
        alert = None
    elif zone["kind"] == "restricted":
        alert = "intrusion" if entered else None
    else:
        alert = "loitering" if longest > budgets.LOITER_SECONDS else None
    return {"alert": alert, "entered": entered, "dwell_s": longest}
