"""Score a running driver against SlopSim's true rover position.

    python tools/sim_eval.py --seconds 55 [--mission "Go to the red ball" --goal 1.8,1.8]
"""
import argparse
import json
import math
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--sim", default="http://127.0.0.1:18090")
p.add_argument("--driver", default="http://127.0.0.1:8088")
p.add_argument("--rover", default="testrover")
p.add_argument("--seconds", type=float, default=55)
p.add_argument("--start", help="x,y,degrees: teleport here first")
p.add_argument("--mission", default="")
p.add_argument("--goal", help="x,y of the thing to reach")
p.add_argument("--radius", type=float, default=.8, help="metres from the goal that count as reached")
a = p.parse_args()


def call(url, body=None, method=None):
    r = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                               {"content-type": "application/json", "X-Driver-Request": "1"}, method=method)
    return json.loads(urllib.request.urlopen(r, timeout=20).read())


def rover():
    return next(r for r in call(a.sim + "/api/live")["rovers"] if r["config"]["name"] == a.rover)


def driver(op, **more):
    call(a.driver + "/api/action", {"op": op, **more})


driver("stop")
if a.start:
    x, y, deg = map(float, a.start.split(","))
    call(f"{a.sim}/api/rovers/{a.rover}", {"config": rover()["config"], "pose": [x, y, math.radians(deg)]}, "PUT")
    # Reconnect so nothing remembered from the old spot leaks into this run.
    driver("connect", on=False)
    time.sleep(3)
    driver("connect", on=True)
    # Moving the rover restarts its video; wait for the live picture to return.
    for _ in range(40):
        time.sleep(1)
        now = call(a.driver + "/api/state")
        if _ > 4 and now["media"] == "webrtc" and (now["frame_age"] or 9) < 1:
            break
driver("mission", text=a.mission)
driver("drive")
goal = tuple(map(float, a.goal.split(","))) if a.goal else None
began, last, cells, dist, bumps, pressed = time.time(), None, set(), 0, 0, False
first, reached, closest = call(a.driver + "/api/state")["decisions"], None, 99
while time.time() - began < a.seconds:
    r = rover()
    at = (r["x"], r["y"])
    if last:
        dist += math.dist(at, last)
    last = at
    cells.add((round(at[0] / .5), round(at[1] / .5)))
    hit = any(r["sensors"]["bumpsAndWheelDrops"][k] for k in ("bumpLeft", "bumpRight"))
    bumps += hit and not pressed
    pressed = hit
    if goal:
        closest = min(closest, math.dist(at, goal))
        if closest < a.radius:
            reached = round(time.time() - began, 1)
            break
    time.sleep(.2)
s = call(a.driver + "/api/state")
driver("stop")
took = time.time() - began
print(json.dumps({"seconds": round(took), "decisions": s["decisions"] - first, "metres": round(dist, 2),
                  "new_half_metre_cells": len(cells), "bumps": bumps, "end": [round(v, 2) for v in last],
                  **({"reached_after": reached, "closest": round(closest, 2)} if goal else {}),
                  "model_seconds": s["llm"]["average"], "lens": s["lens"]}))
