"""Pure, testable motion policy. No model output ever becomes a raw command."""
import math

ACTIONS = ("forward", "reverse", "left", "right", "arc_left", "arc_right", "stop", "dock", "done")
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["action", "clear", "observation", "reason", "pace", "step", "nickname"],
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "clear": {"type": "boolean"},
        "observation": {"type": "string", "maxLength": 240},
        "reason": {"type": "string", "maxLength": 240},
        "pace": {"type": "string", "enum": ["slow", "normal", "fast"]},
        "step": {"type": "string", "enum": ["short", "normal", "long"]},
        "nickname": {"type": "string", "maxLength": 32, "description": "Empty to keep your current name; otherwise your new self-chosen nickname."},
    },
}
CLIFFS = ("cliffLeft", "cliffFrontLeft", "cliffFrontRight", "cliffRight")
LIGHTS = ("lightBumpLeftSignal", "lightBumpFrontLeftSignal", "lightBumpCenterLeftSignal",
          "lightBumpCenterRightSignal", "lightBumpFrontRightSignal", "lightBumpRightSignal")

def validate(d):
    if not isinstance(d, dict) or not {"action","confidence","clear","observation","reason","landmark"} <= set(d) or set(d)-{"action","confidence","clear","observation","reason","landmark","speed_fraction","duration_seconds","nickname"}:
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

def normalize_decision(raw):
    """Normalize model decisions; keep explicit action and path clearance mandatory."""
    if not isinstance(raw,dict) or raw.get("action") not in ACTIONS or type(raw.get("clear")) is not bool:
        raise ValueError("Model must provide a recognized action and explicit boolean clearance")
    notes=[]
    def numeric(k,default,lo,hi):
        v=raw.get(k)
        if isinstance(v,str):
            try: v=float(v)
            except ValueError: v=None
        if type(v) not in (int,float) or not math.isfinite(v):
            if k in raw: notes.append(k+" invalid; using bounded default")
            return default
        n=max(lo,min(hi,v))
        if n!=v: notes.append(k+" bounded to "+str(n))
        return n
    pace={"slow":.25,"normal":.55,"fast":1.0}
    step={"short":.35,"normal":.8,"long":1.6}
    speed=pace.get(raw["pace"]) if isinstance(raw.get("pace"),str) else None
    duration=step.get(raw["step"]) if isinstance(raw.get("step"),str) else None
    def text(k,n):
        return raw[k].strip()[:n] if isinstance(raw.get(k),str) else ""
    d={"action":raw["action"],"clear":raw["clear"],"confidence":numeric("confidence",.5,0,1),
       "observation":text("observation",240),"reason":text("reason",240),"landmark":text("landmark",100),
       "nickname":text("nickname",32),"speed_fraction":numeric("speed_fraction",.25,0,1) if speed is None else speed,
       "duration_seconds":numeric("duration_seconds",.35,.1,2) if duration is None else duration}
    if not d["clear"] or d["action"] in ("stop","dock","done"): d["speed_fraction"]=0
    return validate(d),notes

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
