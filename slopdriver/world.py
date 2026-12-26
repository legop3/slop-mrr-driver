"""What the rover has measured: where it is, where it has been, what it hit.

Everything here is bookkeeping handed to the model as facts. Nothing in this
file chooses where to go. Metres and radians; x forward, y left at the start.
"""
import colorsys
import math
import time
from collections import deque

MM_PER_COUNT = math.pi * 72 / 508.8
CLIFFS = ("cliffLeft", "cliffFrontLeft", "cliffFrontRight", "cliffRight")
LIGHTS = (("left", "lightBumpLeftSignal"), ("front-left", "lightBumpFrontLeftSignal"),
          ("front", "lightBumpCenterLeftSignal"), ("front", "lightBumpCenterRightSignal"),
          ("front-right", "lightBumpFrontRightSignal"), ("right", "lightBumpRightSignal"))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def direction(bearing):
    """Words for a bearing in degrees, left positive."""
    names = ("ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right", "ahead-right")
    return names[round((bearing % 360) / 45) % 8]


def colour_name(code):
    """A plain word for a colour like #E303FC, or ""."""
    try:
        r, g, b = (int(str(code).lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return ""
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if val < .2:
        return "black"
    if sat < .15:
        return "white" if val > .8 else "grey"
    names = ((15, "red"), (42, "orange"), (68, "yellow"), (165, "green"), (195, "turquoise"), (255, "blue"), (315, "purple"), (345, "pink"), (361, "red"))
    name = next(n for limit, n in names if hue * 360 < limit)
    return ("dark " if val < .5 else "pale " if sat < .55 else "") + name


def angle_words(bearing):
    """A bearing the model can feed straight back into turn_left / turn_right."""
    b = math.remainder(bearing, 360)
    if abs(b) < 12:
        return "straight ahead"
    if abs(b) > 165:
        return "directly behind you"
    return f"{abs(round(b / 5) * 5)} degrees to your {'left' if b > 0 else 'right'}"


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


class Odometry:
    """Wheel encoders first: they are cumulative, so lost packets don't lose distance."""

    def __init__(self, wheel_base=0.235):
        self.wheel_base = wheel_base
        self.reset()

    def reset(self):
        self.x = self.y = self.heading = 0.0
        self.travelled = 0.0      # total path length, metres
        self.source = "none"
        self._enc = None
        self.history = deque(maxlen=200)

    @property
    def pose(self):
        return self.x, self.y, self.heading

    def move(self, dist, turn):
        mid = self.heading + turn / 2
        self.x += dist * math.cos(mid)
        self.y += dist * math.sin(mid)
        self.heading += turn      # unwrapped on purpose, so turns can be measured
        self.travelled += abs(dist)
        self.history.append((time.monotonic(), self.pose))

    def update(self, s):
        el, er = s.get("encoderCountsLeft"), s.get("encoderCountsRight")
        if _num(el) and _num(er):
            last, self._enc = self._enc, (el, er)
            self.source = "encoders"
            if last is None:
                self.history.append((time.monotonic(), self.pose))
                return
            dl, dr = (((n - o + 32768) % 65536 - 32768) * MM_PER_COUNT / 1000 for n, o in zip(self._enc, last))
            if max(abs(dl), abs(dr)) < .6:      # bigger means the counter was reset
                self.move((dl + dr) / 2, (dr - dl) / self.wheel_base)
        elif _num(s.get("distanceMm")) and _num(s.get("angleDeg")):
            self.source = "distance/angle"
            if abs(s["distanceMm"]) < 600 and abs(s["angleDeg"]) < 180:
                self.move(s["distanceMm"] / 1000, math.radians(s["angleDeg"]))

    def at(self, stamp):
        """Pose when a camera frame was taken."""
        for t, pose in reversed(self.history):
            if t <= stamp:
                return pose
        return self.history[0][1] if self.history else self.pose


class Contacts:
    """Bumper, cliff and wheel-drop state, with broken sensors filtered out.

    Some rovers report a cliff or bumper permanently. A flag which stays on
    while the rover travels a fair distance cannot be real, so it is ignored
    until it turns off again.
    """
    STUCK = 0.25

    def __init__(self):
        self.since = {}
        self.stuck = set()
        self.active = set()
        self.pushing = False      # shoving something: a bumper that stays pressed is normal then

    def update(self, sensors, travelled):
        b = sensors.get("bumpsAndWheelDrops") or {}
        flags = {k for k in ("bumpLeft", "bumpRight", "wheelDropLeft", "wheelDropRight") if b.get(k) is True}
        flags |= {k for k in CLIFFS if sensors.get(k) is True}
        for k in list(self.since):
            if k not in flags:
                del self.since[k]
                self.stuck.discard(k)
        if self.pushing:
            self.since = {k: v for k, v in self.since.items() if not k.startswith("bump")}
        for k in flags:
            if travelled - self.since.setdefault(k, travelled) > self.STUCK:
                self.stuck.add(k)
        self.active = flags - self.stuck

    @property
    def bump(self):
        l, r = "bumpLeft" in self.active, "bumpRight" in self.active
        return "front" if l and r else "front-left" if l else "front-right" if r else ""

    @property
    def cliff(self):
        return bool(self.active & set(CLIFFS))

    @property
    def wheel_drop(self):
        return bool(self.active & {"wheelDropLeft", "wheelDropRight"})


class Place:
    """Trail, bumps and named things, kept in the odometry frame."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.trail = []
        self.bumps = deque(maxlen=12)
        self.landmarks = {}
        self.looks = deque(maxlen=40)       # poses pictures were judged from
        self.things = deque(maxlen=24)      # (name, floor points, time): what it boxed lately
        self.memory = {}                    # name -> (x, y, times seen): the same, kept for good
        self.spins = deque(maxlen=12)       # (x, y, [(heading, what was there)]) of each full circle

    def looked(self, pose):
        self.looks.append(pose)

    def step(self, pose):
        if not self.trail or math.dist(self.trail[-1], pose[:2]) > .12:
            self.trail = (self.trail + [(round(pose[0], 2), round(pose[1], 2))])[-1500:]

    def bump(self, pose, side, kind="bumped"):
        a = pose[2] + {"front-left": .6, "front-right": -.6}.get(side, 0)
        self.bumps.append((pose[0] + .2 * math.cos(a), pose[1] + .2 * math.sin(a), kind, time.monotonic()))

    def see_things(self, fresh):
        """Add newly boxed things. A new sighting replaces older ones of the same thing."""
        def middle(points):
            return points[len(points) // 2]
        for name, points, _ in fresh:
            name, (x, y) = name.strip().lower(), middle(points)
            ox, oy, n = self.memory.pop(name, (x, y, 0))
            self.memory[name] = (x, y, n + 1 if math.dist((ox, oy), (x, y)) < 1 else 1)
        while len(self.memory) > 40:
            self.memory.pop(next(iter(self.memory)))
        kept = [t for t in self.things if not any(math.dist(middle(t[1]), middle(f[1])) < .6 for f in fresh)]
        self.things.clear()
        self.things.extend(kept + fresh)

    def first_on_the_way(self, start, angle, reach, skip=None, now=None, memory=12, half=.2, around=.3):
        """The first thing boxed in the last seconds that a straight drive would hit: (metres to it, name), or None.

        Reaches back a little, because the thing it is about to clip has often
        just left the picture. skip is a spot it wants to touch, and things within `around` of it don't count.
        """
        now, first = time.monotonic() if now is None else now, None
        c, s = math.cos(angle), math.sin(angle)
        for name, points, t in self.things:
            if now - t > memory or skip and any(math.dist(p, skip) < around for p in points):
                continue
            for x, y in points:
                dx, dy = x - start[0], y - start[1]
                along = dx * c + dy * s
                if 0 < along < reach + half and abs(dy * c - dx * s) < half and (first is None or along < first[0]):
                    first = along, name
        return first

    def recall(self, pose, half):
        """What it knows is around but outside the picture, whose edges are `half` degrees off centre.

        Only outside: told what it saw where it is looking now, it repeats that instead of looking.
        """
        def outside(b):
            return abs(math.remainder(b, 360)) > half
        lines = []
        spin = next((s for s in reversed(self.spins) if math.dist(s[:2], pose[:2]) < 1), None)
        if spin:
            views = [(math.degrees(h - pose[2]), text) for h, text in spin[2]]
            views = [f"{angle_words(b)}: {text}" for b, text in views if text and outside(b)]
            if views:
                lines.append("From your full circle here you know what is outside this picture: " + "; ".join(views) + ".")
        near = []
        for name, (x, y, n) in self.memory.items():
            b, d = self.relative(pose, x, y)
            if n > 1 and d < 6 and outside(b):          # seen once may have been a mistake
                near.append((d, f"{name} {angle_words(b)}, {d:.0f} m" if d > .7 else f"{name} right beside you"))
        if near and not spin:
            lines.append("Outside this picture, from memory: " + "; ".join(t for _, t in sorted(near)[:5]) + ".")
        return lines

    def landmark(self, name, x, y):
        name = name.strip().lower()[:40]
        if name:
            self.landmarks.pop(name, None)
            self.landmarks[name] = (x, y, time.monotonic())
            while len(self.landmarks) > 14:
                self.landmarks.pop(next(iter(self.landmarks)))

    def in_the_way(self, start, target, now=None, memory=90):
        """Does this straight line run back into something it hit a moment ago?"""
        now = time.monotonic() if now is None else now
        (ax, ay), (bx, by) = start[:2], target
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        for x, y, _, t in self.bumps:
            if now - t > memory or not length:
                continue
            along = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / length))
            passes = math.hypot(ax + along * dx - x, ay + along * dy - y)
            # Driving away from the spot it is touching is fine.
            if passes < .15 and passes < math.hypot(x - ax, y - ay) - .04:
                return True
        return False

    @staticmethod
    def relative(pose, x, y):
        dx, dy = x - pose[0], y - pose[1]
        return math.degrees(wrap(math.atan2(dy, dx) - pose[2])), math.hypot(dx, dy)

    def describe(self, pose):
        lines = []
        seen = {}
        for x, y in self.trail[:-1]:
            b, d = self.relative(pose, x, y)
            if .35 < d < 2.5:
                seen[direction(b)] = seen.get(direction(b), 0) + 1
        order = ("ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right", "ahead-right")
        been = [k for k in order if seen.get(k, 0) >= 3]
        if been:
            fresh = [k for k in order if k not in seen]
            lines.append("Already driven through: " + ", ".join(been) + "." +
                         (" Not visited yet: " + ", ".join(fresh) + "." if fresh else ""))
        near = []
        for x, y, kind, _ in reversed(self.bumps):
            b, d = self.relative(pose, x, y)
            text = f"{direction(b)} {d:.1f} m"
            if d < 1.5 and text not in near:
                near.append(text)
        if near:
            lines.append("Invisible-to-you obstacles you hit nearby: " + "; ".join(near[:4]) + ".")
        here = [math.degrees(p[2] - pose[2]) for p in self.looks if math.dist(p[:2], pose[:2]) < .5]
        if len(here) > 1:
            done = {direction(b) for b in here}
            missing = [k for k in ("ahead", "left", "behind", "right") if k not in done
                       and not any(abs(math.remainder(b - {"ahead": 0, "left": 90, "behind": 180, "right": 270}[k], 360)) < 40 for b in here)]
            lines.append("From this spot you have already looked: " + ", ".join(k for k in order if k in done) + "." +
                         (" Not looked yet: " + ", ".join(missing) + "." if missing else " That is every direction, so drive somewhere."))
        marks = []
        for name, (x, y, _) in reversed(self.landmarks.items()):
            b, d = self.relative(pose, x, y)
            if d < 8:
                marks.append(f"{name} is {angle_words(b)}, about {d:.0f} m" if d > .7 else f"{name} is right here")
        if marks:
            lines.append("Where things you noted are now: " + "; ".join(marks[:5]) + ".")
        return lines
