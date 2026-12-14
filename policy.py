"""Pure, testable motion policy. No model output ever becomes a raw command."""
import math

ACTIONS = ("forward", "reverse", "left", "right", "arc_left", "arc_right", "stop", "dock", "done")
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["action", "confidence", "clear", "observation", "reason", "landmark", "speed_fraction", "duration_seconds", "nickname"],
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "clear": {"type": "boolean"},
        "observation": {"type": "string", "maxLength": 240},
        "reason": {"type": "string", "maxLength": 240},
        "landmark": {"type": "string", "maxLength": 100},
        "speed_fraction": {"type": "number", "minimum": 0, "maximum": 1},
        "duration_seconds": {"type": "number", "minimum": 0.1, "maximum": 2},
        "nickname": {"type": "string", "maxLength": 32, "description": "Empty to keep your current name; otherwise your new self-chosen nickname."},
    },
}
CLIFFS = ("cliffLeft", "cliffFrontLeft", "cliffFrontRight", "cliffRight")
LIGHTS = ("lightBumpLeftSignal", "lightBumpFrontLeftSignal", "lightBumpCenterLeftSignal",
          "lightBumpCenterRightSignal", "lightBumpFrontRightSignal", "lightBumpRightSignal")

def validate(d):
    if not isinstance(d, dict) or not {"action","confidence","clear","observation","reason","landmark"} <= set(d) or set(d)-set(SCHEMA["properties"]):
        raise ValueError("Invalid decision fields")
    if d["action"] not in ACTIONS or type(d["clear"]) is not bool:
        raise ValueError("Invalid action or clearance")
    c = d["confidence"]
    if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
        raise ValueError("Invalid confidence")
    for k, n in (("observation", 240), ("reason", 240), ("landmark", 100)):
        if not isinstance(d[k], str) or len(d[k]) > n:
            raise ValueError("Invalid " + k)
    if "nickname" in d and (not isinstance(d["nickname"],str) or len(d["nickname"])>32):
        raise ValueError("Invalid nickname field")
    for k,lo,hi in (("speed_fraction",0,1),("duration_seconds",.1,2)):
        if k in d and (type(d[k]) not in (int,float) or not math.isfinite(d[k]) or not lo<=d[k]<=hi): raise ValueError("Invalid "+k)
    return d

def hazard(sensors, state, *legacy):
    state=state or {}
    if state.get("drivingMode") is False: return "Rover driving mode disabled"
    if any(state.get(k) is True for k in ("docked","docking","dockAssist")): return "Rover docking or docked"
    bumps=sensors.get("bumpsAndWheelDrops") or {}
    if any(bumps.get(k) is True for k in ("wheelDropLeft","wheelDropRight")): return "Wheel drop"
    if any(sensors.get(k) is True for k in CLIFFS): return "Cliff"
    if any((sensors.get("wheelOvercurrents") or {}).get(k) is True for k in ("leftWheel","rightWheel")): return "Wheel overcurrent"
    return None

def contact(sensors):
    bumps=sensors.get("bumpsAndWheelDrops") or {}
    return any(bumps.get(k) is True for k in ("bumpLeft","bumpRight"))

def motion(d, speed):
    validate(d)
    v=round(max(0,min(500,int(speed)))*d.get("speed_fraction",.5))
    t=d.get("duration_seconds",.8)
    if not d["clear"] or d["action"] in ("stop","dock","done") or not v: return 0,0,0
    return {"forward":(v,v,t),"reverse":(-v,-v,min(t,.6)),
            "left":(-v,v,t),"right":(v,-v,t),
            "arc_left":(v//3,v,t),"arc_right":(v,v//3,t)}[d["action"]]

def integrate(pose, sensors):
    """Incremental OI distance/angle only; never invent position from commands."""
    d, a = sensors.get("distanceMm"), sensors.get("angleDeg")
    if type(d) not in (float,int) or type(a) not in (float,int) or not math.isfinite(d) or not math.isfinite(a):
        return None
    if abs(d) > 500 or abs(a) > 180:
        return None
    x,y,h = pose
    mid = math.radians(h+a/2)
    return [round(x+d*math.cos(mid),1), round(y+d*math.sin(mid),1), round((h+a)%360,1)]
