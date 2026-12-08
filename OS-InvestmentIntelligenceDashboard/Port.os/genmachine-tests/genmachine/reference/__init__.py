"""Reference logic: the decision functions the device agent must implement.

In mock mode the tests call these in-process. In device mode the same calls
go to the agent as POST /v1/logic/<name> with the keyword arguments as a JSON
body, and the agent must answer with the same JSON shape.
"""
from __future__ import annotations

from genmachine.reference import control, intent, security, sensors

REGISTRY = {
    "route_intent": intent.route_intent,
    "evaluate_zone": security.evaluate_zone,
    "validate_reading": sensors.validate_reading,
    "detect_anomalies": sensors.detect_anomalies,
    "diagnose": sensors.diagnose,
    "alert_state": sensors.alert_state,
    "route_request": control.route_request,
    "process_command": control.process_command,
    "select_link": control.select_link,
    "appstore_op": control.appstore_op,
    "validate_config": control.validate_config,
    "sanitize_command": control.sanitize_command,
}
