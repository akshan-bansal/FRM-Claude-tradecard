"""Security Monitor: restricted-zone intrusion and loitering."""
from __future__ import annotations


def point_in_polygon(x: float, y: float, polygon: list) -> bool:
    inside, j = False, len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < xi + (y - yi) * (xj - xi) / (yj - yi):
            inside = not inside
        j = i
    return inside


def evaluate_zone(zone: dict, track: list, authorized: bool, loiter_seconds: float = 30) -> dict:
    """zone: {"kind": "restricted" | "watch", "polygon": [[x, y], ...]}
    track: [[t_seconds, x, y], ...], one person's foot points in time order."""
    entered, longest, run_start = False, 0.0, None
    for t, x, y in track:
        if point_in_polygon(x, y, zone["polygon"]):
            entered = True
            if run_start is None:
                run_start = t
            longest = max(longest, t - run_start)
        else:
            run_start = None
    alert = None
    if not authorized:
        if zone["kind"] == "restricted" and entered:
            alert = "intrusion"
        elif zone["kind"] == "watch" and longest > loiter_seconds:
            alert = "loitering"
    return {"alert": alert, "entered": entered, "dwell_s": longest}
