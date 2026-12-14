"""Pure, testable motion policy. No model output ever becomes a raw command."""
import math

ACTIONS = ("forward", "left", "right", "arc_left", "arc_right", "stop", "done")
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["action", "confidence", "clear", "observation", "reason", "landmark"],
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "clear": {"type": "boolean"},
        "observation": {"type": "string", "maxLength": 240},
        "reason": {"type": "string", "maxLength": 240},
        "landmark": {"type": "string", "maxLength": 100},
        "nickname": {"type": "string", "maxLength": 32, "description": "Empty to keep your current name; otherwise your new self-chosen nickname."},
    },
}
CLIFFS = ("cliffLeft", "cliffFrontLeft", "cliffFrontRight", "cliffRight")
LIGHTS = ("lightBumpLeftSignal", "lightBumpFrontLeftSignal", "lightBumpCenterLeftSignal",
          "lightBumpCenterRightSignal", "lightBumpFrontRightSignal", "lightBumpRightSignal")

def validate(d):
    if not isinstance(d, dict) or not set(SCHEMA["required"]) <= set(d) or set(d)-set(SCHEMA["properties"]):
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
    return d

def hazard(sensors, state, require_cliff=True, require_bump=True, light_limit=900):
    if not isinstance(state, dict) or state.get("drivingMode") is not True:
        return "Driving mode unavailable"
    if any(state.get(k) is True for k in ("docked", "docking", "dockAssist")):
        return "Docking or docked"
    if (state.get("help") or {}).get("needed"):
        return "Rover needs help"
    if any((state.get("battery") or {}).get(k) is True for k in ("critical", "low", "needsCharge")):
        return "Battery requires charging"
    b = sensors.get("bumpsAndWheelDrops") or {}
    if any(b.get(k) is True for k in ("wheelDropLeft", "wheelDropRight")):
        return "Wheel drop"
    if any(sensors.get(k) is True for k in CLIFFS):
        return "Cliff"
    if require_cliff and any(sensors.get(k) is not False for k in CLIFFS):
        return "Cliff coverage missing"
    if any(b.get(k) is True for k in ("bumpLeft", "bumpRight")):
        return "Bumper contact"
    if require_bump and any(b.get(k) is not False for k in ("bumpLeft", "bumpRight", "wheelDropLeft", "wheelDropRight")):
        return "Bumper/wheel-drop coverage missing"
    if sensors.get("virtualWall") is True:
        return "Virtual wall"
    if any((sensors.get("wheelOvercurrents") or {}).get(k) is True for k in ("leftWheel", "rightWheel")):
        return "Wheel overcurrent"
    if any((sensors.get("lightBumper") or {}).get(k) is True for k in ("frontLeft", "centerLeft", "centerRight", "frontRight")):
        return "Front proximity"
    if any(type(sensors.get(k)) in (int, float) and sensors[k] >= light_limit for k in LIGHTS[1:5]):
        return "Front proximity signal"
    return None

def motion(d, speed):
    validate(d)
    speed = max(0, min(150, int(speed)))
    if not d["clear"] or d["confidence"] < 0.65:
        return 0, 0, 0
    v = speed
    return {"forward": (v,v,0.8), "left": (-v,v,0.45), "right": (v,-v,0.45),
            "arc_left": (v//3,v,0.65), "arc_right": (v,v//3,0.65),
            "stop": (0,0,0), "done": (0,0,0)}[d["action"]]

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
