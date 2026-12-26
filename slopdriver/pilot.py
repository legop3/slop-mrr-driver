"""Carries out one movement the model asked for, and reports what happened.

The pilot steers wheels toward the exact target it was given. It never picks a
target, never detours and never backs away by itself. Its only independent
action is to stop.
"""
import asyncio
import math
import time
from dataclasses import dataclass, field

from .world import wrap


@dataclass
class Move:
    kind: str                       # "go", "turn" or "back"
    target: tuple = ()              # go: world (x, y)
    heading: float = 0.0            # turn: world heading, unwrapped
    distance: float = 0.0           # back: metres
    label: str = ""
    start: tuple = (0, 0, 0)
    began: float = 0.0
    planned: float = 0.0            # go: metres to cover at the start
    push: float = 0.0               # go: keep going this far after touching something
    touched: float | None = None    # go: distance counter when it touched
    result: str = ""
    ok: bool = False
    done: asyncio.Event = field(default_factory=asyncio.Event)


class Pilot:
    TICK = .05

    def __init__(self, odo, contacts, place, send, blocked, on_contact=None):
        self.odo, self.contacts, self.place = odo, contacts, place
        self.send = send            # async (left mm/s, right mm/s)
        self.blocked = blocked      # () -> reason the rover must not move, or ""
        self.on_contact = on_contact or (lambda side: None)
        self.near = lambda: False   # is something close in front, by the touchless bumper?
        self.cruise = 250
        self.move = None
        self.wheels = (0, 0)
        self._sent = 0
        self._ignore = set()        # contacts already present when the move began

    @property
    def moving(self):
        return self.move is not None

    def start(self, move):
        if self.move:
            self._finish("replaced by your newer decision", True)
        move.start, move.began = self.odo.pose, time.monotonic()
        if move.kind == "go":
            move.planned = math.dist(self.odo.pose[:2], move.target)
        self._progress = (time.monotonic(), self.odo.pose, self.odo.travelled)
        self._ignore = set(self.contacts.active)
        self.move = move
        return move

    def _finish(self, result, ok=False):
        m, self.move = self.move, None
        if m:
            m.result, m.ok = result, ok
            m.done.set()

    async def halt(self, reason):
        self._finish(reason)
        await self._wheels(0, 0, force=True)

    async def _wheels(self, left, right, force=False):
        pair = (round(left), round(right))
        now = time.monotonic()
        # Re-send at 10 Hz while moving; send a stop straight away, once.
        if force or pair != self.wheels and pair == (0, 0) or any(pair) and now - self._sent >= .095:
            self.wheels, self._sent = pair, now
            await self.send(*pair)

    def eta(self):
        """Rough seconds left in the current move."""
        m = self.move
        if not m:
            return 0
        x, y, h = self.odo.pose
        if m.kind == "go":
            d = math.dist((x, y), m.target)
            err = abs(wrap(math.atan2(m.target[1] - y, m.target[0] - x) - h))
            return d * 1000 / self.cruise + err / 1.2
        if m.kind == "turn":
            return abs(m.heading - h) / 1.2
        return 1

    def _hit(self):
        """A new bump, drop or cliff since this move began."""
        c = self.contacts
        new = c.active - self._ignore
        self._ignore &= c.active
        kind = self.move.kind
        if new & {"wheelDropLeft", "wheelDropRight"}:
            return "a wheel dropped off an edge or the rover was lifted"
        if kind != "back" and any(k.startswith("cliff") for k in new):
            self.place.bump(self.odo.pose, "front", "drop-off")
            return "stopped at a drop-off in the floor right in front"
        if self.move.push:
            if c.bump and self.move.touched is None:
                self.move.touched = self.odo.travelled
            return ""
        if kind != "back" and any(k.startswith("bump") for k in new):
            side = c.bump or "front"
            self.place.bump(self.odo.pose, side)
            self.on_contact(side)
            return f"bumped into something on your {side}"
        return ""

    def _steer(self):
        """Wheel speeds for the current move, or None when it is complete."""
        m, (x, y, h) = self.move, self.odo.pose
        base = self.odo.wheel_base * 1000
        spin_max = min(self.cruise, 170)
        if m.kind == "turn":
            err = m.heading - h
            if abs(err) < math.radians(2.5):
                return None
            v = math.copysign(max(35, min(spin_max, abs(err) * 170)), err)
            return -v, v
        if m.kind == "back":
            left = m.distance - math.dist((x, y), m.start[:2])
            if left < .01:
                return None
            v = max(50, min(self.cruise, 200, left * 900))
            return -v, -v
        dx, dy = m.target[0] - x, m.target[1] - y
        d = math.hypot(dx, dy)
        if m.touched is not None and self.odo.travelled - m.touched >= m.push:
            return None
        err = wrap(math.atan2(dy, dx) - h)
        if d < .06 or d < .25 and abs(err) > 1.0:
            return None
        if abs(err) > .45:
            v = math.copysign(max(45, min(spin_max, abs(err) * 170)), err)
            return -v, v
        v = max(70, min(self.cruise, d * 700, 90 if self.near() and not m.push else 1000, 150 if m.push else 1000))
        w = max(-1.2, min(1.2, 2.2 * err)) * base / 2
        return v - w, v + w

    async def tick(self):
        m = self.move
        if not m:
            if self.wheels != (0, 0):
                await self._wheels(0, 0, force=True)
            return
        why = self.blocked()
        if why:
            self._finish("stopped: " + why)
        elif hit := self._hit():
            self._finish(hit)
        else:
            t, pose, _ = self._progress
            now = time.monotonic()
            moved = math.dist(pose[:2], self.odo.pose[:2]) > .015 or abs(pose[2] - self.odo.pose[2]) > .03
            if moved:
                self._progress = (now, self.odo.pose, 0)
            elif now - t > 1.6:
                self._finish("wheels were driven but the rover did not move: it is stuck on something")
            elif now - m.began > 25:
                self._finish("ran out of time")
        if self.move:
            speeds = self._steer()
            if speeds is None:
                self._finish("done", True)
            else:
                await self._wheels(*speeds)
        if not self.move:
            await self._wheels(0, 0, force=True)

    async def run(self):
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._finish("stopped: " + (str(e) or type(e).__name__)[:120])
                self.wheels = (0, 0)
            await asyncio.sleep(self.TICK)
